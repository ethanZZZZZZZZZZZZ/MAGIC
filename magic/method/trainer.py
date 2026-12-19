"""Train MAGIC, fit calibration parameters and evaluate all seen classes."""
import json
import math
import random

import numpy as np
import torch
from torch.nn import functional as F

from magic import center_replay, convergence, engine
from magic import prototype_calibration, replay_calibration, soft_prototype_readout
from magic.data.houston_npy import HoustonNpyInputs
from magic.objectives import object_balanced_ce
from .observations import MaskedHouston, Observations, STATES
from . import ma_training


def blocks(size, batch_size):
    for start in range(0, size, batch_size):
        yield np.arange(start, min(start+batch_size, size))


@torch.no_grad()
def features(model, batch, batch_size, *, encoded=False):
    model.eval()
    collected = []
    device = next(model.parameters()).device
    for rows in blocks(len(batch.codes), batch_size):
        part = batch.take(rows)
        with engine.amp(device):
            tokens = part if encoded else part.encode(model)
            out = tokens.views(model, features_only=True)
            collected.append(Observations.in_input_order(out, 'features').float().cpu())
    return torch.cat(collected)


@torch.no_grad()
def update_means(model, x, labels, old, seen):
    head = model.heads[-1]
    unit = F.normalize(x.double(), dim=1, eps=1e-6)
    means = torch.stack([unit[labels == c].mean(0) for c in range(old, seen)])
    if not torch.isfinite(means).all() or (means.norm(dim=1) < 1e-6).any():
        raise ValueError('Current training classes need finite observed-view means')
    head.weight.copy_(F.normalize(means,dim=1).to(head.weight))
    head.counts.copy_(torch.bincount(labels-old, minlength=seen-old).to(head.counts))
    head.updates.add_(1)


@torch.no_grad()
def fit_metrics(model, x, labels):
    device = next(model.parameters()).device
    logits = torch.cat([head(x.to(device)) for head in model.heads], dim=1).cpu()
    return float(F.cross_entropy(logits, labels)), 100*int((logits.argmax(1) == labels).sum())/len(labels)


def fit_stage(model, batch, labels, cached, cached_y, bounds, stage, settings, spec, smoke, gm=None,
              missing_history=None):
    old, seen = bounds[stage:stage+2]
    device = next(model.parameters()).device
    batch_size, eval_batch = spec['batch_size'], spec['eval_batch_size']
    lr, minimum = settings['lr'], settings['epochs']
    steps_per_epoch = math.ceil(len(labels)/batch_size)
    names = dict(model.named_parameters())
    trainable = [v for _,v in sorted(names.items()) if v.requires_grad]
    frozen = {k for k,v in names.items() if not v.requires_grad}
    frozen_digest = engine.parameters_digest(model, frozen)
    if stage and any(not k.endswith('.up.weight') for k,v in names.items() if v.requires_grad):
        raise RuntimeError('Only shared/private expert up-projections may train during increments')
    groups = trainable
    if stage == 0:
        # The Houston2018 base stage scales the learning rate of the LiDAR-only pool.
        ratio = settings.get('lidar_ratio', 1.)
        if ratio != 1.:
            lidar_names = [n for n,v in sorted(names.items()) if v.requires_grad and '.lidar_only.' in n]
            assert lidar_names
            groups = [dict(params=[v for n,v in sorted(names.items()) if v.requires_grad and n not in lidar_names], lr=lr),
                      dict(params=[names[n] for n in lidar_names], lr=lr*ratio)]
            print('BASE_LR', lr, lr*ratio, len(lidar_names), flush=True)
    optimizer = torch.optim.AdamW(groups, lr=lr, betas=tuple(spec['betas']),
                                  weight_decay=0. if stage else spec['weight_decay'])
    policy = convergence.settings(spec['training_convergence'])
    scheduler = engine.scheduler_for(optimizer, steps_per_epoch*settings['schedule_epochs'],
                                     smoke, policy['tail_lr_ratio'])
    x = features(model, batch, eval_batch)
    update_means(model, x, labels, old, seen)
    loss_sum, n_steps, total, replay_rows = 0., 0, 0, 0
    history = []
    expand = not getattr(model, 'observed_only', False)
    for epoch in convergence.epochs(minimum, policy):
        if gm is not None:
            gm.refresh(x,labels)
        order = torch.randperm(len(labels)).numpy()
        for start in range(0,len(order),batch_size):
            rows = order[start:start+batch_size]
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with engine.amp(device):
                tokens = batch.take(rows).encode(model, augment=True)
                new_groups = tokens.views(model, expand=expand)
                loss = object_balanced_ce(new_groups, labels[rows].to(device))
                if stage:
                    draw = torch.randperm(len(cached_y))[:spec['replay_batch_size']].numpy()
                    groups = cached.take(draw).views(model, expand=expand)
                    loss = loss + object_balanced_ce(groups, cached_y[draw].to(device))
                    replay_rows += len(draw)
            if gm is not None:
                with torch.autocast(device_type=device.type,enabled=False):
                    loss=loss+gm.opts['weight']*gm.loss(new_groups,tokens.codes,labels[rows].to(device))
            if stage:
                penalty = missing_history.penalty(model.expert_weights())
                loss = loss + penalty.float()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.detach())
            n_steps += 1
            total += 1
            if smoke and n_steps == 2:
                break
        x = features(model, batch, eval_batch)
        update_means(model, x, labels, old, seen)
        if smoke or (epoch+1) % spec['diagnostic_every'] == 0:
            current_loss, current_oa = fit_metrics(model, x, labels)
            values = dict(objective_loss=loss_sum/n_steps, current_loss=current_loss, current_oa=current_oa)
            if stage:
                replay_x = features(model, cached, eval_batch, encoded=True)
                values['replay_loss'], values['replay_oa'] = fit_metrics(model, replay_x, cached_y)
            elif settings.get('per_state_stop', False):
                # Include diagnostics for each observed input state in convergence checks.
                with torch.no_grad():
                    z = torch.cat([head(x.to(device)) for head in model.heads], dim=1).cpu()
                    ce = F.cross_entropy(z, labels, reduction='none')
                    ok = z.argmax(1) == labels
                for code, name in enumerate(('complete','hsi','lidar')):
                    subset = batch.codes == code
                    if subset.any():
                        values[name+'_loss'] = float(ce[subset].mean())
                        values[name+'_oa'] = 100*int(ok[subset].sum())/int(subset.sum())
            point = convergence.measure(history, epoch+1, minimum, values, policy)
            if not stage:
                point['lr_next'] = scheduler.get_last_lr()
                print('BASE_DIAG', epoch+1, json.dumps(values), flush=True)
            print('FIT', stage, epoch+1, round(current_loss,5), round(current_oa,2), point['converged'], flush=True)
            loss_sum, n_steps = 0., 0
            if smoke or point['converged']:
                break
    assert engine.parameters_digest(model, frozen) == frozen_digest
    assert replay_rows == (min(spec['replay_batch_size'],len(cached_y))*total if stage else 0)
    fit = dict(epochs=epoch+1, steps=total, replay_ce_rows=replay_rows, history=history,
               frozen_parameters_unchanged=True)
    if gm is not None:
        fit['gaussian_margin'] = gm.audit(allow_inactive=missing_history is not None)
    return fit


@torch.no_grad()
def update_memory(model, old_memory, batch, row_ids, labels, x, bounds, stage, spec):
    budget = spec['replay_memory']['max_samples']
    old, seen = bounds[stage:stage+2]
    plan = center_replay.select_current(x, labels, dict(source_train_ids=row_ids, source_split='train',
        source_stage=stage, view='observed', augmented=False), bounds, stage, budget)
    selected = np.asarray([row for c in range(old,seen) for row in plan['new_classes'][str(c)]['ids']])
    position = {int(row):i for i,row in enumerate(row_ids)}
    new_positions = [position[int(row)] for row in selected]
    # Store FP16 stem tokens only for the sensors truly visible on each selected row.
    current = batch.take(new_positions).encode(model).to('cpu', torch.float16)
    parts = [current]
    kept = np.array([], dtype=np.int64)
    old_y = torch.empty(0, dtype=torch.long)
    if old_memory is not None:
        old_y_all = old_memory['labels']
        keep_pos = np.concatenate([np.flatnonzero(old_y_all.numpy() == c)[:plan['target_per_class'][c]]
                                   for c in range(old)])
        kept, old_y = old_memory['ids'][keep_pos], old_y_all[keep_pos]
        parts.insert(0, Observations(**old_memory['tokens']).take(keep_pos))
    result = dict(ids=np.concatenate([kept,selected]), labels=torch.cat([old_y,labels[new_positions]]),
                  tokens=Observations.concat(parts).cpu_record(), interface_sha=model.interface_hash())
    assert torch.bincount(result['labels']).tolist() == plan['target_per_class']
    assert len(result['ids']) == len(set(result['ids'])) == budget
    assert engine.encoded_size(result) <= spec['replay_bytes']
    return result, plan


def accuracies(logits, labels, mask, old):
    y, predictions = labels[mask], logits[mask].argmax(1)
    if not len(y):
        return dict(n=0, oa=None, aa=None, old_oa=None, new_oa=None, kappa=None, h_mean=None)
    correct = predictions == y
    def percent(sel):
        return 100*int(correct[sel].sum())/int(sel.sum()) if sel.any() else None
    unique = np.unique(y)
    # Cohen's unweighted kappa uses both marginals over all currently visible classes.
    counts = np.bincount(y, minlength=logits.shape[1]).astype(np.int64)
    guessed = np.bincount(predictions, minlength=logits.shape[1]).astype(np.int64)
    n, hits = len(y), int(correct.sum())
    cross = int(counts @ guessed)
    kappa = (n * hits - cross) / (n * n - cross) if n * n != cross else None
    prev, added = percent(y < old), percent(y >= old)
    h_mean = None
    if prev is not None and added is not None:
        h_mean = 2 * prev * added / (prev + added) if prev + added else 0.0
    return dict(n=n, oa=100*hits/n, aa=float(np.mean([percent(y == c) for c in unique])),
                old_oa=prev, new_oa=added, kappa=kappa, h_mean=h_mean)


def evaluate_scores(logits, y, codes, bounds, stage, previous):
    per_state = {state:accuracies(logits,y,codes==i,bounds[stage]) for i,state in enumerate(STATES)}
    per_task, known_task = [], []
    for lo,hi in zip(bounds[:stage+1],bounds[1:stage+2]):
        mask = (y >= lo) & (y < hi)
        per_task.append(accuracies(logits,y,mask,bounds[stage])['oa'])
        # Diagnostic matching DeLo's zero-padded task head at test time.
        known = np.zeros((int(mask.sum()),bounds[-1]),dtype=logits.dtype)
        known[:,lo:hi] = logits[mask,lo:hi]
        known_task.append(float((known.argmax(1)==y[mask]).mean()*100))
    return dict(**accuracies(logits,y,np.ones(len(y),dtype=bool),bounds[stage]), by_state=per_state,
                task_oa=per_task, ap=float(np.mean(per_task)),
                known_task_oa=known_task, known_task_ap=float(np.mean(known_task)))


@torch.no_grad()
def predict(model, data, stage, readout, affine, spec, smoke):
    model.eval()
    ids = np.concatenate([data.ids['test',s] for s in range(stage+1)])
    if smoke:
        ids = np.concatenate([ids[data.y['test'][ids]==c][:8] for c in range(data.bounds[stage+1])])
    raw = []
    with soft_prototype_readout.use_readout(model, readout, spec['prototype_readout']['temperature']):
        batch_size = spec.get('prediction_batch_size', spec['eval_batch_size'])
        for rows in blocks(len(ids), batch_size):
            with engine.amp(data.device):
                tokens = data.batch('test',ids[rows]).encode(model)
                raw.append(Observations.in_input_order(tokens.views(model),'logits').float().cpu())
            if len(ids) >= 100000 and ((rows[-1]+1) % (100*batch_size) == 0 or rows[-1]+1 == len(ids)):
                print('EVAL', stage, int(rows[-1]+1), len(ids), flush=True)
    raw = torch.cat(raw)
    return dict(row_ids=ids, y=data.y['test'][ids], codes=data.tables['test'][ids], raw=raw.numpy(),
                logits=prototype_calibration.apply_scores(raw,affine).numpy())


def run_condition(folder, parent, policy, ratio, condition, inputs, smoke):
    folder.mkdir(parents=True, exist_ok=True)
    device = inputs.device
    seed = parent['seed']
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    data = MaskedHouston(inputs, policy, ratio, condition, allow_absent_sensor=True)
    config = dict(parent=parent, protocol=data.protocol, smoke=smoke,
        construction='Full prediction uses joint, HSI and LiDAR experts; each single uses the same modality experts',
        conditioning='Paired, calibrated all-seen margins on current training objects; persistent per-expert moments')
    ma_options = parent['missing_aware_history']
    if ma_options.get('gap_rule') == 'probability_margin':
        config['conditioning'] = 'Per-branch object means with paired probability-margin gap; natural missing objects have zero gap'
    if parent.get('view_routing') == 'exclusive':
        config['construction'] = 'One KV pool per view; complete training objects also supervise both single views'
    history = None
    config_file = folder/'config.json'
    if config_file.exists() and json.loads(config_file.read_text()) != json.loads(json.dumps(config)):
        raise ValueError('Existing condition has different inputs or protocol')
    engine.save_json(config_file, config)
    engine.save_npz(folder/'masks.npz', data.tables)
    model = ma_training.build_model(parent, device)
    memory = bank = readout = None
    stages, raw_stages = [], []
    opts = parent['prototype_calibration']
    schedules = [parent['base_training'], *parent['fixed_stages']]
    for stage, settings in enumerate(schedules):
        old, seen = data.bounds[stage:stage+2]
        ck_file = folder/f'stage{stage}.pt'
        if ck_file.exists():
            ck = torch.load(ck_file,map_location='cpu',weights_only=False)
            if ck['config_sha256'] != engine.sha(config_file):
                raise ValueError('Checkpoint belongs to a different condition')
            model = ma_training.build_model(parent, device)
            model.load_compact_state_dict(ck['model'])
            model.freeze_interface()
            history = ma_training.build_history(model, ma_options)
            history.load_state_dict(ck['missing_history'])
            if int(history.last_committed_stage) != stage:
                raise ValueError('Expert history and saved training stage disagree')
            bank, readout, memory = ck['statistics'], ck['readout'], ck['memory']
            affine = ck['score_calibration']
            if engine.sha(folder/f'stage{stage}.npz') != ck['prediction_sha256']:
                raise ValueError('Saved stage predictions changed')
            stages.append(ck['result'])
            raw_stages.append(ck['result']['uncalibrated'])
            engine.restore_rng(ck['rng'],device)
            continue
        cached = cached_y = before = after = None
        if stage:
            assert memory['interface_sha'] == model.interface_hash()
            cached = Observations(**memory['tokens']).to(device,torch.float32)
            cached_y = memory['labels']
            before = features(model,cached,opts['feature_batch_size'],encoded=True)
        native_base = stage == 0 and parent.get('expert_profile') == 'historical_relu'
        if native_base:
            incremental_model = model
            model = ma_training.build_model(parent, device, native_base=True)
        model.expand_stage(range(old, seen), STATES)
        if not native_base:
            if history is None:
                history = ma_training.build_history(model, ma_options)
            history.begin_stage(model.expert_weights(), stage)
        row_ids = data.ids['train',stage]
        current = data.batch('train', row_ids)
        labels = torch.from_numpy(data.y['train'][row_ids].copy())
        gm = None
        previous_affine = affine if stage else None
        if stage and 'gaussian_margin' in parent:
            from .gaussian_margin import GaussianMargin
            gm=GaussianMargin(bank,readout,previous_affine,parent['gaussian_margin'],parent,stage,device)
        fit = fit_stage(model,current,labels,cached,cached_y,data.bounds,stage,settings,parent,smoke,gm,history)
        if not stage:
            model.freeze_interface()
            if native_base:
                model = ma_training.import_historical_base(incremental_model, model)
                history = ma_training.build_history(model, ma_options)
                history.begin_stage(model.expert_weights(), stage)
        x = features(model,current,opts['feature_batch_size'])
        if stage:
            after = features(model,cached,opts['feature_batch_size'],encoded=True)
        bank, stat_audit = replay_calibration.update_statistics(bank,x,labels,before,after,cached_y,opts)
        readout = soft_prototype_readout.append_birth_centers(readout,x,labels,seed)
        calibration = None
        affine = prototype_calibration.identity_state(data.bounds[:stage+2])
        if stage:
            with soft_prototype_readout.use_readout(model,readout,parent['prototype_readout']['temperature']):
                affine, calibration = replay_calibration.calibrate_scores(model, bank, x, labels, after, cached_y,
                    opts,stage,smoke=smoke,convergence=convergence.settings(parent['training_convergence']),
                    check_every=parent['diagnostic_every'],
                    margin_config=((gm.opts,previous_affine) if gm is not None and gm.opts.get('calibration_loss','ce_and_margin') == 'ce_and_margin' else None))
            assert calibration['all_model_tensors_unchanged'] and calibration['old_replay_rows'] == len(cached_y)
        moment_counts = ma_training.commit_stage(model, history, current, labels, stage, readout, affine, parent)
        memory, selection = update_memory(model,memory,current,row_ids,labels,x,data.bounds,stage,parent)
        assert np.array_equal(memory['tokens']['codes'], data.tables['train'][memory['ids']])
        prediction = predict(model, data, stage, readout, affine, parent, smoke)
        previous = [s['metrics'] for s in stages]
        def assess(key, earlier):
            return evaluate_scores(prediction[key],prediction['y'],prediction['codes'],data.bounds,stage,earlier)
        raw = assess('raw',raw_stages)
        result = dict(stage=stage, seen_classes=seen, epochs=fit['epochs'],
            calibration_epochs=calibration['epochs'] if calibration else 0,
            uncalibrated=raw, metrics=assess('logits',previous), train_n=len(labels),
            memory_per_class=selection['target_per_class'], moment_views=moment_counts)
        predfile = folder/f'stage{stage}.npz'
        engine.save_npz(predfile,prediction)
        engine.save_torch(ck_file,dict(config_sha256=engine.sha(config_file), model=model.compact_state_dict(),
            statistics=bank, readout=readout, score_calibration=affine, memory=memory, fit=fit,
            selection=selection, transport=stat_audit, calibration=calibration, result=result,
            prediction_sha256=engine.sha(predfile), rng=engine.rng_state(device),
            missing_history=history.state_dict()))
        stages.append(result)
        raw_stages.append(raw)
        engine.save_json(folder/'results.json',dict(complete=stage==len(schedules)-1,stages=stages,smoke=smoke))
        print('STAGE_RESULT',folder.name, seen, round(result['metrics']['oa'],4), round(result['metrics']['ap'],4),
              fit['epochs'], flush=True)
        del current, x, cached
    engine.save_json(folder/'results.json',dict(complete=True,stages=stages,smoke=smoke))
    return stages


def run_experiment(args, parent, policy, ratio, condition):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(parent['deterministic_algorithms'])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    reader = HoustonNpyInputs
    if parent['dataset'] == 'muffle':
        from magic.data.muffle import MuffleInputs
        reader = MuffleInputs
    elif parent['dataset'] == 'houston2017':
        from magic.data.houston2017 import Houston2017Inputs
        reader = Houston2017Inputs
    data = reader(parent['data_root'], torch.device(args.device), task_sizes=parent['task_sizes'])
    folder = args.run / args.case
    print('CONDITION_START', args.case, flush=True)
    run_condition(folder, parent, policy, ratio, condition, data, args.smoke)
    print('CONDITION_COMPLETE', folder / 'results.json', flush=True)

"""Missingness-aware historical response protection for shared modality experts.

Inputs are actual routed/scaled low-rank features u, in token order, before B.
Each example contributes its token-averaged second moment. Pool scope retains
cross-expert terms from experts jointly selected on the same token.
"""
import math
from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F


FULL = 'complete'
MODAL = ('hsi_only', 'lidar_only')


def _group_weights(experts):
    grouped = defaultdict(dict)
    for layer, pool, index, weight in experts:
        members = grouped[layer, pool]
        if index in members or weight.ndim != 2 or pool not in (FULL, *MODAL):
            raise ValueError('Invalid expert layout')
        members[index] = weight
    result = {}
    for key, members in grouped.items():
        if set(members) != set(range(len(members))):
            raise ValueError('Expert indices must be contiguous from zero')
        result[key] = tuple(members[i] for i in range(len(members)))
    return result


class _Group(nn.Module):
    """History for one layer and pool, with separate or concatenated expert inputs."""

    def __init__(self, weights, joint, response_scope):
        super().__init__()
        sample = weights[0]
        shape = (len(weights), *sample.shape)
        self.register_buffer('anchor', sample.detach().new_zeros(shape))
        blocks, width = (1, len(weights) * shape[2]) if response_scope == 'pool' else (len(weights), shape[2])
        matrix = sample.new_zeros((blocks, width, width), dtype=torch.float64)
        self.register_buffer('full', matrix)
        self.register_buffer('counts', torch.zeros(2, dtype=torch.long, device=sample.device))
        if not joint:
            self.register_buffer('missing', torch.zeros_like(matrix))
            self.register_buffer('gap', torch.zeros_like(matrix))

    def matrix(self, gamma):
        nf, nm = self.counts
        full = self.full / nf.clamp_min(1)
        if not hasattr(self, 'missing'):
            return full
        present = (self.counts > 0).sum().clamp_min(1)
        return (full + self.missing / nm.clamp_min(1)) / present + gamma * self.gap / nm.clamp_min(1)


def _margin(logits, labels):
    if logits.ndim != 2 or len(logits) != len(labels) or not torch.isfinite(logits).all():
        raise ValueError('Expected finite seen-class scores for every row')
    labels = labels.to(logits.device)
    targets = F.one_hot(labels, num_classes=logits.shape[1]).bool()
    if logits.shape[1] == 1:
        # There is no competing class, hence no defined paired risk.
        return logits[:, 0] * 0
    return logits.gather(1, labels[:, None]).flatten() - logits.masked_fill(targets, -torch.inf).max(1).values


def _relative_gradient(margin, parameters, eps):
    gradients = torch.autograd.grad(margin, parameters, retain_graph=True, create_graph=False,
                                    allow_unused=True)
    squares = [g.detach().double().square().sum() for g in gradients if g is not None]
    if not squares:
        raise RuntimeError('Scorer is disconnected from the shared modality pool')
    return torch.stack(squares).sum().sqrt() / (margin.detach().double() + eps)


@torch.no_grad()
def _probability_gap(outputs, labels, diagnostics):
    """Compare independent, calibrated predictions for the same complete object."""
    margins = {}
    for view, out in outputs.items():
        logits = out['logits']
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite branch logits in probability margin')
        margins[view] = _margin(logits.double().softmax(dim=1), labels)
    weights = {}
    for pool in MODAL:
        a = 0.5 * (margins[FULL] - margins[pool]).clamp_min(0)
        weights[pool] = a
        diag = diagnostics[pool]
        diag['paired'] += len(a)
        diag['positive'] += int((a > 0).sum())
        diag['positive_with_single_margin_nonpositive'] += int(((a > 0) & (margins[pool] <= 0)).sum())
        diag['sum_a'] += float(a.sum())
        diag['sum_joint_margin'] += float(margins[FULL].sum())
        diag['sum_single_margin'] += float(margins[pool].sum())
    return weights


class MissingAwareHistory(nn.Module):
    """Stage-end accumulator, cumulative statistics, and per-stage B snapshot.

    Call begin_stage, optimize with penalty, collect one deterministic pass into
    new_accumulator(), then commit. Save state_dict separately from the model.
    """

    def __init__(self, experts, beta=1., gamma=1., eps=1e-6,
                 beta_joint=None, beta_modality=None, view_routing='exclusive', gap_rule='relative_gradient',
                 response_scope='expert'):
        super().__init__()
        if view_routing not in ('exclusive', 'fused'):
            raise ValueError('Unknown view routing')
        self.view_routing = view_routing
        if response_scope not in ('expert', 'pool'):
            raise ValueError('Unknown historical response scope')
        self.response_scope = response_scope
        if gap_rule not in ('relative_gradient', 'probability_margin'):
            raise ValueError('Unknown history gap rule')
        if gap_rule == 'probability_margin' and view_routing != 'exclusive':
            raise ValueError('Probability margins require independent branch predictions')
        self.gap_rule = gap_rule
        self.beta_joint = float(beta if beta_joint is None else beta_joint)
        self.beta_modality = float(beta if beta_modality is None else beta_modality)
        self.gamma, self.eps = float(gamma), float(eps)
        if not all(math.isfinite(x) and x >= 0 for x in (self.beta_joint, self.beta_modality, self.gamma)):
            raise ValueError('History weights must be finite and nonnegative')
        if not math.isfinite(self.eps) or self.eps <= 0:
            raise ValueError('Invalid sensitivity epsilon')
        weights = _group_weights(experts)
        if {pool for _, pool in weights} != {FULL, *MODAL}:
            raise ValueError('History expects one joint and two modality pools')
        self.names = {key: 'l%d_%s' % key for key in sorted(weights)}
        self.groups = nn.ModuleDict({name: _Group(weights[key], key[1] == FULL, response_scope)
                                     for key, name in self.names.items()})
        self.register_buffer('last_committed_stage', torch.tensor(-1, dtype=torch.long))
        self.register_buffer('active_stage', torch.tensor(-1, dtype=torch.long))

    def _weights(self, experts):
        weights = _group_weights(experts)
        if weights.keys() != self.names.keys():
            raise ValueError('History and model have different expert pools')
        return weights

    @torch.no_grad()
    def begin_stage(self, experts, stage):
        if stage != int(self.last_committed_stage) + 1 or int(self.active_stage) != -1:
            raise RuntimeError('Open stages once and in training order')
        weights = self._weights(experts)
        for key, name in self.names.items():
            self.groups[name].anchor.copy_(torch.stack(weights[key]))
        self.active_stage.fill_(stage)

    def penalty(self, experts):
        """Beta-weighted sum of two separately averaged, differentiable penalties."""
        if int(self.active_stage) < 0:
            raise RuntimeError('Open a stage before evaluating history protection')
        weights = self._weights(experts)
        terms = {True: [], False: []}
        for key, name in self.names.items():
            group = self.groups[name]
            delta = (torch.stack(weights[key]) - group.anchor).double()
            matrix = group.matrix(self.gamma)
            expert_count, out_dim, rank = delta.shape
            if self.response_scope == 'pool':
                delta = delta.transpose(0, 1).reshape(1, out_dim, expert_count * rank)
            energy = .5 * (delta.bmm(matrix) * delta).sum(dim=(1, 2))
            # Keep the previous 1/E coefficient on diagonal terms. Only the
            # additional cross-expert terms change the training objective.
            if self.response_scope == 'pool':
                energy = energy / expert_count
            terms[key[1] == FULL].append(energy)
        return (self.beta_joint * torch.cat(terms[True]).mean() +
                self.beta_modality * torch.cat(terms[False]).mean())

    def new_accumulator(self):
        stage = int(self.active_stage)
        if stage < 0:
            raise RuntimeError('Begin a stage before collecting history')
        sums = {}
        for key, name in self.names.items():
            group = self.groups[name]
            fields = ('full', 'counts') if key[1] == FULL else ('full', 'missing', 'gap', 'counts')
            sums[key] = {field: torch.zeros_like(getattr(group, field)) for field in fields}
        diagnostics = {p: dict(paired=0, valid=0, positive=0, sum_full_v=0., sum_missing_v=0.,
                               sum_a=0.) for p in MODAL}
        if self.gap_rule == 'probability_margin':
            diagnostics = {p: dict(paired=0, positive=0, positive_with_single_margin_nonpositive=0,
                                   sum_a=0., sum_joint_margin=0., sum_single_margin=0.) for p in MODAL}
        return dict(stage=stage, sums=sums, diagnostics=diagnostics,
                    views={s: 0 for s in (FULL, *MODAL)})

    def collect_batch(self, acc, experts, labels, outputs):
        """Homogeneous objects: either a complete batch with all paired logits,
        or naturally incomplete objects with their sole observed view. The
        three outputs in a paired batch must have the identical object order.
        """
        if acc['stage'] != int(self.active_stage) or int(self.active_stage) < 0:
            raise RuntimeError('Accumulator is not for this open stage')
        paired = FULL in outputs
        if (paired and set(outputs) != {FULL, *MODAL}) or (
                not paired and (len(outputs) != 1 or not set(outputs) <= set(MODAL))):
            raise ValueError('Use three aligned outputs or one naturally observed modality')
        if labels.ndim != 1 or labels.dtype != torch.long or not len(labels):
            raise ValueError('Require nonempty class labels')
        n = len(labels)
        risk = {}
        if paired and len({out['logits'].shape for out in outputs.values()}) != 1:
            raise ValueError('Compared views must score the same class universe')
        if paired and self.gap_rule == 'probability_margin':
            risk = _probability_gap(outputs, labels, acc['diagnostics'])
        elif paired:
            weights = self._weights(experts)
            margins = {view: _margin(out['logits'], labels) for view, out in outputs.items()}
            for pool in MODAL:
                theta = tuple(b for key, members in weights.items() if key[1] == pool for b in members)
                valid = (margins[FULL].detach() > 0) & (margins[pool].detach() > 0)
                indices = valid.nonzero().flatten().tolist()
                a = torch.zeros_like(margins[FULL], dtype=torch.float64)
                vf, vm = [], []
                for i in indices:
                    # The exclusive full prediction has no path to any modality B.
                    if self.view_routing == 'fused':
                        vf.append(_relative_gradient(margins[FULL][i], theta, self.eps))
                    vm.append(_relative_gradient(margins[pool][i], theta, self.eps))
                diag = acc['diagnostics'][pool]
                diag['paired'] += n
                diag['valid'] += len(indices)
                if indices:
                    v_missing = torch.stack(vm)
                    v_full = torch.stack(vf) if vf else torch.zeros_like(v_missing)
                    a[valid] = (v_missing-v_full).clamp_min(0) / (v_full+v_missing+self.eps)
                    if not torch.isfinite(a).all():
                        raise ValueError('Nonfinite relative margin sensitivity')
                    diag['sum_full_v'] += float(v_full.sum())
                    diag['sum_missing_v'] += float(v_missing.sum())
                    diag['sum_a'] += float(a.sum())
                    diag['positive'] += int((a > 0).sum())
                risk[pool] = a
        for view, out in outputs.items():
            entries = out['expert_inputs']
            fused_full = view == FULL and self.view_routing == 'fused'
            expected = {key for key in self.names if fused_full or key[1] == view}
            if set(entries) != expected:
                raise ValueError('Incomplete or unexpected active pool inputs')
            masks = out.get('expert_token_masks', {})
            for key, u in entries.items():
                with torch.no_grad():
                    group = self.groups[self.names[key]]
                    if (u.ndim != 4 or u.shape[0] != n or u.shape[1] == 0 or
                            tuple(u.shape[2:]) != (len(group.anchor), group.anchor.shape[-1])):
                        raise ValueError('Require effective inputs [object,token,expert,rank]')
                    u = u.detach().to(group.full)
                    if key in masks:
                        mask = masks[key].to(device=u.device)
                        if mask.dtype != torch.bool or mask.shape != u.shape[:2]:
                            raise ValueError('Invalid participating token mask')
                        u = u.masked_fill(~mask[:, :, None, None], 0)
                        token_counts = mask.sum(1)
                    else:
                        token_counts = u.new_full((n,), u.shape[1], dtype=torch.long)
                    if self.response_scope == 'pool':
                        u = u.flatten(2).unsqueeze(2)
                    p = torch.einsum('nter,ntes->ners', u, u)
                    p = p / token_counts.clamp_min(1)[:, None, None, None]
                    sums = acc['sums'][key]
                    slot = 'full' if view == FULL else 'missing'
                    sums[slot].add_(p.sum(0))
                    sums['counts'][int(view != FULL)].add_((token_counts > 0).sum())
                    if view in risk:
                        sums['gap'].add_((p * risk[view][:, None, None, None].to(p)).sum(0))
            acc['views'][view] += n

    @torch.no_grad()
    def commit(self, acc, stage):
        if stage < 0 or stage != int(self.active_stage) or acc['stage'] != stage:
            raise RuntimeError('History statistics can be committed once per stage')
        if sum(acc['views'].values()) == 0:
            raise ValueError('Cannot commit an empty phase')
        # Validate all staged contributions before changing persistent buffers.
        if any(not torch.isfinite(t).all() for group in acc['sums'].values() for t in group.values()):
            raise ValueError('Nonfinite stage history')
        for key, values in acc['sums'].items():
            group = self.groups[self.names[key]]
            for field, tensor in values.items():
                getattr(group, field).add_(tensor)
        self.last_committed_stage.fill_(stage)
        self.active_stage.fill_(-1)
        summary = {}
        for pool, diag in acc['diagnostics'].items():
            if self.gap_rule == 'probability_margin':
                paired, total = diag['paired'], acc['views'][pool]
                summary[pool] = dict(**diag, objects=total,
                    mean_a_paired=diag['sum_a']/paired if paired else None,
                    mean_a_all_objects=diag['sum_a']/total if total else None)
                continue
            valid, seen = diag['valid'], acc['views'][pool]
            summary[pool] = dict(**diag,
                mean_v_full_valid=diag['sum_full_v']/valid if valid else None,
                mean_v_missing_valid=diag['sum_missing_v']/valid if valid else None,
                mean_a_all_single_views=diag['sum_a']/seen if seen else None,
                mean_a_valid=diag['sum_a']/valid if valid else None)
        key = 'probability_margin_gap' if self.gap_rule == 'probability_margin' else 'paired_sensitivity'
        return dict(stage=stage, views=dict(acc['views']),
                    cumulative_counts={name: self.groups[name].counts.tolist()
                                       for name in self.names.values()}, **{key: summary})

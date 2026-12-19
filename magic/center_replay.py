"""Global replay budget allocated over classes, with birth-stage center ranking."""
import numpy as np
import torch
from torch.nn import functional as F

from .multicenter import fit_two_centers


def class_quotas(budget, seen):
    if type(budget) is not int or not 1 <= seen <= budget:
        raise ValueError('Mean transport needs at least one cached sample per seen class')
    quotient, remainder = divmod(budget, seen)
    return [quotient + int(label < remainder) for label in range(seen)]


def _cluster_representatives(rows, raw, unit, quota, seed):
    """Produce a shrinking-cache prefix: majority medoid, minority medoid, then proportional extras."""
    if len(rows) == 1 or (1 - unit.mv(unit[0])).clamp_min(0).sum().item() <= 1e-10:
        order = np.argsort(rows, kind='stable')[:quota]
        return dict(candidate_count=len(rows), ids=rows[order].tolist(),
                    cluster_counts=[len(rows)], selected_clusters=[0]*len(order),
                    cosine_distances=(1-unit[order].mv(unit[0])).clamp(0,2).tolist())
    centers, stats = fit_two_centers(raw.numpy(), seed)
    similarity = (unit @ centers.double().T).numpy()
    assignments = similarity.argmax(axis=1)
    counts = np.bincount(assignments, minlength=2)
    if counts.tolist() != stats['counts']:
        raise RuntimeError('Stored spherical centers do not reproduce the training partition')
    ranked = []
    distances = (1 - similarity).clip(0,2)
    for cluster in range(2):
        candidates = np.flatnonzero(assignments == cluster)
        order = np.lexsort((rows[candidates], distances[candidates,cluster]))
        ranked.append(candidates[order])
    chosen, modes = [], []
    used = np.zeros(2, dtype=int)
    for index in range(min(quota,len(rows))):
        if index < 2:
            cluster = index
        else:
            deficit = counts/counts.sum()*(index+1) - used
            cluster = int(np.where(used<counts, deficit, -np.inf).argmax())
        chosen.append(ranked[cluster][used[cluster]])
        modes.append(cluster)
        used[cluster] += 1
    return dict(candidate_count=len(rows), ids=rows[chosen].tolist(), cluster_counts=counts.tolist(),
                selected_clusters=modes, cosine_distances=distances[chosen,modes].tolist())


def select_current(features, labels, collection, bounds, stage, budget, *, selection='nearest_class_center', seed=0):
    old, seen = bounds[stage:stage + 2]
    quotas = class_quotas(budget, seen)
    ids = np.asarray(collection['source_train_ids'], dtype=np.int64)
    if (collection['source_split'] != 'train' or collection['source_stage'] != stage
            or collection['view'] not in ('complete', 'observed') or collection['augmented']
            or features.ndim != 2 or labels.shape != (len(features),)
            or ids.shape != (len(features),) or len(np.unique(ids)) != len(ids)
            or labels.unique(sorted=True).tolist() != list(range(old, seen))):
        raise ValueError('Center selection needs ordered, unaugmented current training features')
    if selection not in ('nearest_class_center','nearest_cluster_centers'):
        raise ValueError('Unknown replay representative selection')
    raw = features.detach().cpu().double()
    if not torch.isfinite(raw).all() or (raw.norm(dim=1) <= 0).any():
        raise ValueError('Cannot rank nonfinite or zero training features by cosine distance')
    unit = F.normalize(raw, dim=1)
    selections = {}
    for label in range(old, seen):
        mask = labels.cpu() == label
        rows, vectors = ids[mask.numpy()], unit[mask]
        if selection == 'nearest_cluster_centers':
            selections[str(label)] = _cluster_representatives(rows,raw[mask],vectors,quotas[label],seed+label)
            continue
        center = vectors.mean(dim=0)
        if center.norm() < 1e-12:
            raise ValueError('The class has no defined mean feature direction')
        distances = (1 - vectors.mv(F.normalize(center, dim=0))).clamp(0, 2).numpy()
        ranked = np.lexsort((rows, distances))
        keep = ranked[:quotas[label]]
        selections[str(label)] = dict(candidate_count=len(rows), ids=rows[keep].tolist(),
            cosine_distances=distances[keep].tolist(),
            nearest_excluded_distance=float(distances[ranked[len(keep)]]) if len(keep) < len(rows) else None)
    if selection == 'nearest_cluster_centers':
        return dict(max_samples=budget, target_per_class=quotas, new_classes=selections,
                    feature='complete unaugmented final CLS', metric='cosine distance to own spherical cluster center',
                    tie_break='ascending training row ID', old_retention='prefix: majority first, minority second, then proportional extras')
    return dict(max_samples=budget, target_per_class=quotas, new_classes=selections,
        feature=collection['view'] + ' unaugmented final CLS', metric='cosine distance to mean unit feature direction',
                tie_break='ascending training row ID', old_retention='prefix of original birth-center ranking')


def check_memory(memory, audit, budget, seen):
    plan = audit['center_replay']
    quotas = class_quotas(budget, seen)
    counts = torch.bincount(memory['labels'], minlength=seen).tolist()
    if (plan['max_samples'] != budget or plan['target_per_class'] != quotas or len(counts) != seen
            or counts != audit['memory_per_class'] or len(memory['ids']) > budget
            or any(not 1 <= n <= q for n, q in zip(counts, quotas))):
        raise ValueError('Checkpoint cache differs from its global replay budget')
    for label, item in plan['new_classes'].items():
        if memory['ids'][memory['labels'] == int(label)].tolist() != item['ids']:
            raise ValueError('Cached new examples differ from the recorded center ranking')

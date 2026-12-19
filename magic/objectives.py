"""Average supervised view losses per source object."""
import torch
import torch.nn.functional as F


def _local_rows(rows, device):
    return torch.as_tensor(rows, device=device, dtype=torch.long)


def _object_means(parts, n_objects):
    # Concatenate before scatter to avoid giving more weight to a large group.
    values = torch.cat([value for _, value in parts])
    rows = torch.cat([_local_rows(r, values.device) for r, _ in parts])
    totals = values.new_zeros(n_objects).index_add(0, rows, values)
    counts = torch.bincount(rows, minlength=n_objects)
    return totals / counts.clamp_min(1), counts


def object_balanced_ce(groups, labels):
    """One average per original object, regardless of its number of legal views."""
    if not groups:
        if len(labels):
            raise ValueError("Objects without any legal view")
        return torch.zeros((), device=labels.device, requires_grad=True)
    parts = []
    for rows, out in groups.values():
        logits = out["logits"].float()
        idx = _local_rows(rows, logits.device)
        targets = labels.to(device=logits.device, dtype=torch.long).index_select(0, idx)
        parts.append((idx, F.cross_entropy(logits, targets, reduction="none")))
    means, counts = _object_means(parts, len(labels))
    if (counts == 0).any():
        raise ValueError("Each object requires at least one legal view")
    return means.mean()

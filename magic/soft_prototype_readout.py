"""Birth-class spherical centers for soft prototype calibration and evaluation."""
from contextlib import ExitStack, contextmanager

import torch

from .multicenter import fit_two_centers, soft_scores


def append_birth_centers(bank, features, labels, seed):
    """Append two train-set centers for each newly introduced class in head order."""
    old = 0 if bank is None else len(bank['centers'])
    classes = labels.unique(sorted=True).tolist()
    if classes != list(range(old, old + len(classes))) or not classes:
        raise ValueError('Only the contiguous new classes may enter the prototype bank')
    centers, counts = [], []
    for label in classes:
        directions, info = fit_two_centers(features[labels == label].detach().cpu().numpy(), seed + label)
        centers.append(directions)
        counts.append(info['counts'])
    new = dict(centers=torch.stack(centers), counts=torch.tensor(counts, dtype=torch.long))
    if bank is None:
        return new
    return {key:torch.cat((bank[key], new[key]), dim=0) for key in new}


@contextmanager
def use_readout(model, bank, temperature):
    """Use the archived occupancy-weighted cosine mixture only inside calibration or inference."""
    if bank is None:
        yield
        return
    if sum(head.out_features for head in model.heads) != len(bank['centers']):
        raise ValueError('Two-center readout and model class order differ')
    device = next(model.parameters()).device
    centers = bank['centers'].to(device)
    counts = bank['counts'].to(device=device, dtype=torch.float32)
    log_priors = (counts / counts.sum(1, keepdim=True)).log()
    start = 0
    with ExitStack() as stack:
        for head in model.heads:
            end = start + head.out_features

            def score(module, inputs, output, directions=centers[start:end], weights=log_priors[start:end]):
                return soft_scores(inputs[0], directions, weights, temperature, module.scale)

            stack.callback(head.register_forward_hook(score).remove)
            start = end
        yield

"""Spherical class prototypes for Houston readout and replay selection."""
import numpy as np
import torch
from torch.nn import functional as F


def fit_two_centers(features, seed, starts=12):
    """Spherical Lloyd iterations on unit rows, maximizing summed cosine similarity."""
    x = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if len(x) < 2 or not np.isfinite(norms).all() or np.any(norms <= 1e-8):
        raise ValueError('Need finite nonzero training features to fit two directions')
    x = x / norms
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(starts):
        first = int(rng.integers(len(x)))
        distances = np.maximum(1 - x @ x[first], 0.)
        distances[first] = 0.
        if distances.sum() <= 1e-10:
            raise ValueError('The class has only one distinct direction')
        second = rng.choice(len(x), p=distances / distances.sum())
        centers = x[[first, second]]
        assignment = (x @ centers.T).argmax(axis=1)
        for iteration in range(1, 201):
            counts = np.bincount(assignment, minlength=2)
            if not np.all(counts):
                break
            means = np.stack([x[assignment == cluster].mean(axis=0) for cluster in range(2)])
            lengths = np.linalg.norm(means, axis=1, keepdims=True)
            if np.any(lengths < 1e-8):
                break
            centers = means / lengths
            similarity = x @ centers.T
            updated = similarity.argmax(axis=1)
            if np.array_equal(updated, assignment):
                objective = float(similarity.max(axis=1).sum())
                if best is None or objective > best[0]:
                    order = np.argsort(-counts, kind='stable')
                    best = (objective, centers[order].copy(), counts[order].tolist(), iteration)
                break
            assignment = updated
    if best is None:
        raise RuntimeError('No converged nonempty two-center solution')
    objective, centers, counts, iterations = best
    return torch.tensor(centers, dtype=torch.float32), dict(
        counts=counts, mean_assigned_cosine=objective / len(x),
        center_cosine=float(centers[0] @ centers[1]), lloyd_iterations=iterations)


def soft_scores(features, centers, log_priors, temperature, scale):
    """Log mixture of angular similarities, with priors normalized within each class."""
    with torch.autocast(device_type=features.device.type, enabled=False):
        query = F.normalize(features.float(), dim=-1, eps=1e-6)
        similarity = F.linear(query, centers.flatten(0, 1)).reshape(-1, len(centers), 2)
        return (scale * temperature) * torch.logsumexp(
            similarity / temperature + log_priors.unsqueeze(0), dim=-1)

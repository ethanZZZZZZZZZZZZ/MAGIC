"""Checkpoint I/O, deterministic training state and optimizer scheduling."""
from contextlib import nullcontext
import hashlib
import io
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

from . import convergence as cv


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4*1024**2), b''):
            h.update(b)
    return h.hexdigest()


def save_json(path, value):
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf8')
    temp.replace(path)


def save_torch(path, value):
    temp = path.with_suffix('.pt.tmp')
    torch.save(value, temp)
    temp.replace(path)


def save_npz(path, values):
    temp = path.with_suffix('.npz.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f, **values)
    temp.replace(path)


def parameters_digest(model, names):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if name in names:
            h.update(name.encode())
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def encoded_size(memory):
    stream = io.BytesIO()
    torch.save(memory, stream)
    return stream.tell()


def amp(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()


def scheduler_for(optimizer, steps, smoke, tail_ratio=None):
    warmup = 0 if smoke else int(.1*steps)
    def scale(step):
        if step < warmup:
            return step/max(1, warmup)
        progress = (step-warmup)/max(1, steps-warmup)
        if tail_ratio is not None:
            return cv.rate_ratio(progress, tail_ratio)
        return .5*(1+math.cos(math.pi*min(progress, 1)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def rng_state(device):
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None,
                numpy=np.random.get_state(), python=random.getstate())


def restore_rng(state, device):
    torch.set_rng_state(state['torch'])
    if device.type=='cuda' and state['cuda'] is not None: torch.cuda.set_rng_state(state['cuda'], device)
    np.random.set_state(state['numpy']); random.setstate(state['python'])

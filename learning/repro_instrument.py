"""Reproduction instrumentation (measurement only; does not change any algorithm).

Writes one JSON object per line to `metrics.jsonl` in the run directory, and
captures the per-step `train_loss` values that policy.py sends to wandb.log.
"""

import json
import os
import random
import resource
import time

import numpy as np
import torch
import wandb

METRICS_FILE = 'metrics.jsonl'
LOSSES = []


def now():
    return time.time()


def maxrss_mb():
    'Peak resident set size of this process (MB).'
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def cuda_peak_mb(device=None):
    if not torch.cuda.is_available():
        return None
    try:
        return torch.cuda.max_memory_allocated(device) / 2**20
    except Exception:
        return None


def record(event: dict, path: str = METRICS_FILE):
    event = dict(event)
    event.setdefault('time', now())
    with open(path, 'a') as f:
        f.write(json.dumps(event) + '\n')


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def install_wandb_tap():
    'Wraps wandb.log so that train_loss values are also kept in LOSSES.'
    original = wandb.log

    def tapped(data, *args, **kwargs):
        if isinstance(data, dict) and 'train_loss' in data:
            LOSSES.append(float(data['train_loss']))
        return original(data, *args, **kwargs)

    wandb.log = tapped


def pop_losses():
    out = LOSSES[:]
    LOSSES.clear()
    return out

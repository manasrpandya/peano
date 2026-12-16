#!/usr/bin/env python3
"""Phase 5: offline, matched-compute contrastive-policy experiment (multi-positive ConPoLe).

Data (fixed, from the pilot runs; no new search):
  R2  = successful episodes accumulated by R2 up to iteration 3 (tactics tactic000/001,
        negatives recomputed by the trainer with those tactics).
  R1x = successful episodes of the independent bare run R1, rewritten with R2's tactics and
        negatives recomputed in R2's domain ("additional trajectories" for the same task).
Split: by problem text (md5 % 5 == 0 -> held-out), so no held-out problem is seen in training.

Conditions (same architecture/hyper-parameters as the released config, 2048 gradient steps,
batch size 1, Adam lr 1e-3; model init and example sampling seeded by `seed`):
  single      : upstream loss  -log softmax(s)[positive]
  multi       : multi-positive loss  -log sum_{c in P(s)} softmax(s)[c], where P(s) is the set
                of actions observed as positive at the identical state string anywhere in the
                *training* set (negatives that are positives elsewhere are no longer pushed down)
  single_noaug: upstream loss without solution augmentation (augmentation probability 0)
  data in {R2, R2+R1x}: 2x2 design separates "more trajectories" from "different loss".

Held-out metrics, per decision kind (arrow choice / outcome choice):
  acc_recorded : argmax == recorded positive
  acc_any      : argmax in the set of positives known for that state (train+held-out)
  nll          : -log p(recorded positive)

Usage: cd learning && ../.venv/bin/python ../research/offline_policy.py --out ../results/offline_policy --seeds 0 1 2 3 4
"""
import argparse
import collections
import hashlib
import json
import os
import pickle
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'learning'))

import numpy as np  # noqa: E402
import omegaconf  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fnn  # noqa: E402
import wandb  # noqa: E402

import policy as P  # noqa: E402
from policy import ContrastivePolicy, ExampleType  # noqa: E402
from domain import make_domain  # noqa: E402
from tactics import rewrite_episode_using_tactics  # noqa: E402

wandb.log = lambda *a, **k: None
RUNS = os.path.join(HERE, '..', 'reproduction', 'runs')


class MultiPositivePolicy(ContrastivePolicy):
    'ContrastivePolicy with a multi-positive (supervised-contrastive style) objective.'
    positives_by_state: dict = {}

    def get_loss(self, batch):
        losses = []
        for e in batch:
            if e.type != ExampleType.STATE_ACTION:
                raise ValueError('only state-action examples are used in this config')
            cands = [e.positive] + e.negatives
            p = self.score_arrows(cands, e.state)
            pos = self.positives_by_state.get(e.state, set()) | {e.positive}
            mask = torch.tensor([c in pos for c in cands], device=p.device)
            logp = p.log_softmax(-1)
            losses.append(-torch.logsumexp(logp[mask], dim=0))
        return torch.stack(losses).mean()


def problem_is_heldout(problem: str) -> bool:
    return int(hashlib.md5(problem.encode()).hexdigest(), 16) % 5 == 0


def load_data(cache):
    if os.path.exists(cache):
        return pickle.load(open(cache, 'rb'))
    tac = pickle.load(open(f'{RUNS}/pilot_R2/tactics-3.pkl', 'rb'))
    r2 = [e for e in pickle.load(open(f'{RUNS}/pilot_R2/episodes-3.pkl', 'rb')) if e.success]
    r1 = [e for e in pickle.load(open(f'{RUNS}/pilot_R1/episodes-3.pkl', 'rb')) if e.success]
    r1x = []
    for e in r1:
        d = make_domain(e.domain, tac)
        e = rewrite_episode_using_tactics(e, d, tac)
        e.recompute_negatives(d)
        r1x.append(e)
    data = {'R2': r2, 'R1x': r1x}
    pickle.dump(data, open(cache, 'wb'))
    return data


def decisions(episodes):
    'All (state, positive, negatives, kind) decision points (as in extract_examples w/o augmentation).'
    out = []
    for e in episodes:
        for i, a in enumerate(e.actions):
            if e.negative_actions[i]:
                out.append((e.states[i], a, list(e.negative_actions[i]), 'arrow' if i % 2 == 0 else 'outcome'))
    return out


def positives_map(episodes):
    m = collections.defaultdict(set)
    for s, a, _, _ in decisions(episodes):
        m[s].add(a)
    return m


@torch.no_grad()
def evaluate(model, dec, known_pos):
    model.eval()
    res = collections.defaultdict(lambda: {'n': 0, 'acc_recorded': 0, 'acc_any': 0, 'nll': 0.0})
    for s, a, negs, kind in dec:
        cands = [a] + negs
        p = model.score_arrows(cands, s).log_softmax(-1)
        k = int(p.argmax())
        r = res[kind]
        r['n'] += 1
        r['acc_recorded'] += int(k == 0)
        r['acc_any'] += int(cands[k] in known_pos.get(s, {a}))
        r['nll'] += float(-p[0])
    out = {}
    for kind, r in res.items():
        out[kind] = {'n': r['n'], 'acc_recorded': r['acc_recorded'] / r['n'],
                     'acc_any': r['acc_any'] / r['n'], 'nll': r['nll'] / r['n']}
    tot = sum(r['n'] for r in res.values())
    out['all'] = {m: sum(res[k][m] for k in res) / tot for m in ('acc_recorded', 'acc_any', 'nll')}
    out['all']['n'] = tot
    model.train()
    return out


def run(cond, data_name, seed, train, heldout_dec, known_pos_all, device, cfg):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    c = omegaconf.OmegaConf.create(omegaconf.OmegaConf.to_container(cfg))
    if cond == 'single_noaug':
        c.solution_augmentation_probability = 0.0
    if cond == 'multi':
        MultiPositivePolicy.positives_by_state = positives_map(train)
        m = MultiPositivePolicy(c)
    else:
        m = ContrastivePolicy(c)
    m = m.to(device)
    t0 = time.time()
    m.fit(train)
    fit_s = time.time() - t0
    ev = evaluate(m, heldout_dec, known_pos_all)
    return {'condition': cond, 'data': data_name, 'seed': seed, 'train_episodes': len(train),
            'train_decisions': len(decisions(train)), 'fit_seconds': fit_s,
            'gradient_steps': c.gradient_steps, 'device': str(device), 'heldout': ev}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, nargs='*', default=[0, 1, 2, 3, 4])
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--steps', type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = omegaconf.OmegaConf.load(os.path.join(HERE, '..', 'learning', 'config', 'trainer.yaml')).trainer.model
    if a.steps:
        cfg.gradient_steps = a.steps
    data = load_data(os.path.join(a.out, 'data_cache.pkl'))
    split = {k: ([e for e in v if not problem_is_heldout(e.problem)],
                 [e for e in v if problem_is_heldout(e.problem)]) for k, v in data.items()}
    heldout = split['R2'][1] + split['R1x'][1]
    heldout_dec = decisions(heldout)
    known_pos_all = positives_map(data['R2'] + data['R1x'])
    trains = {'R2': split['R2'][0], 'R2+R1x': split['R2'][0] + split['R1x'][0]}
    info = {k: {'train_episodes': len(v), 'train_decisions': len(decisions(v)),
                'multi_positive_states': sum(1 for s, ps in positives_map(v).items() if len(ps) > 1),
                'states': len(positives_map(v))} for k, v in trains.items()}
    tr_states = set(s for v in trains.values() for s, *_ in decisions(v))
    info['heldout'] = {'episodes': len(heldout), 'decisions': len(heldout_dec),
                       'states_also_in_train': sum(1 for s, *_ in heldout_dec if s in tr_states),
                       'multi_positive_states': sum(1 for s, *_ in heldout_dec if len(known_pos_all.get(s, ())) > 1)}
    print(json.dumps(info, indent=1), flush=True)
    path = os.path.join(a.out, 'results.jsonl')
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l); done.add((r['condition'], r['data'], r['seed']))
    plan = [('single', 'R2'), ('multi', 'R2'), ('single', 'R2+R1x'), ('multi', 'R2+R1x'), ('single_noaug', 'R2')]
    json.dump(info, open(os.path.join(a.out, 'data_info.json'), 'w'), indent=1)
    for seed in a.seeds:
        for cond, dn in plan:
            if (cond, dn, seed) in done:
                continue
            r = run(cond, dn, seed, trains[dn], heldout_dec, known_pos_all, torch.device(a.device), cfg)
            print(cond, dn, seed, json.dumps(r['heldout']['all']), '%.0fs' % r['fit_seconds'], flush=True)
            with open(path, 'a') as f:
                f.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Equivalence tests: grouped tactic induction vs the untouched upstream `tactics.induce_tactics`.

Run:  cd learning && ../.venv/bin/python -m pytest -q test_tactic_induction_fast.py
Uses saved trajectories from reproduction/runs (skipped if absent) plus synthetic tactics.
"""
import contextlib
import glob
import io
import os
import pickle
import random

import pytest

import tactics as T
from tactics import Tactic, Step
import tactic_induction_fast as F

RUNS = os.path.join(os.path.dirname(__file__), '..', 'reproduction', 'runs')
EPISODE_FILES = sorted(glob.glob(os.path.join(RUNS, 'pilot_R*', 'episodes-[0-3].pkl')))  # full runs: see research/bench_induction.py replay


def upstream(*args, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return T.induce_tactics(*args, **kw)


def key(ts):
    return [(t.name, t.steps) for t in ts]


def scored_key(scored):
    return [(t.name, t.steps, s) for t, s in scored]


# ------------------------------------------------------------- exactness of the signature test
def _rand_slice(rng, name):
    arrows = ['eval', 'rewrite', '+_comm', 'tactic000']
    n = rng.randint(2, 4)
    steps = []
    for i in range(n):
        args = []
        for _ in range(rng.randint(1, 2)):
            if i > 0 and rng.random() < 0.6:
                args.append(f'?{rng.randrange(i)}' + rng.choice(['', '@type@1', '@*']))
            else:
                args.append(rng.choice(['x', 'y', '2', '(x + 1)']) + rng.choice(['', '@type@0']))
        steps.append(Step([rng.choice(arrows)], args, f'?{i}'))
    return Tactic(name, steps).abstract_concrete_arguments()


def test_generalize_nonnull_iff_same_signature():
    rng = random.Random(0)
    ts = [_rand_slice(rng, f't{i}') for i in range(300)]
    for a in ts:
        for b in ts:
            assert (a.generalize(b, 'g') is not None) == (F.signature(a) == F.signature(b))


def test_occurrence_only_within_signature_for_lggs():
    rng = random.Random(1)
    ts = [_rand_slice(rng, f't{i}') for i in range(200)]
    for a in ts[:60]:
        for b in ts[:60]:
            g = a.generalize(b, 'g')
            if g is None:
                continue
            for s in ts:
                if g.is_generalization_of(s)[0]:
                    assert F.signature(s) == F.signature(g)


@pytest.mark.parametrize('seed', range(5))
def test_synthetic_induction_equivalence(seed):
    rng = random.Random(seed)
    ts = [_rand_slice(rng, f't{i}') for i in range(250)]
    st_r, st_g = {}, {}
    lg_r = F.lggs_original(ts, st_r)
    lg_g, _ = F.lggs_grouped(ts, st_g)
    assert [(t.name, t.steps) for t in lg_r] == [(t.name, t.steps) for t in lg_g]
    assert st_g['generalize_calls'] <= st_r['generalize_calls']
    # same set iteration order (same insertion order)
    assert [(t.name, t.steps) for t in list(set(lg_r))] == [(t.name, t.steps) for t in list(set(lg_g))]


# ------------------------------------------------------------- real trajectories
@pytest.mark.skipif(not EPISODE_FILES, reason='no saved runs')
@pytest.mark.parametrize('path', EPISODE_FILES)
@pytest.mark.parametrize('min_score', [0, 50])
def test_real_episodes_equivalence(path, min_score):
    eps = pickle.load(open(path, 'rb'))
    k = path.rsplit('-', 1)[1].split('.')[0]
    tpath = os.path.join(os.path.dirname(path), f'tactics-{k}.pkl')
    existing = pickle.load(open(tpath, 'rb')) if os.path.exists(tpath) else []
    for ex in ([], existing):
        up = upstream(eps, 3, min_score, list(ex), None)
        st_r, st_g = {}, {}
        ref = F.induce_tactics_reference(eps, 3, min_score, list(ex), None, stats=st_r)
        fast = F.induce_tactics_grouped(eps, 3, min_score, list(ex), None, stats=st_g)
        assert key(up) == key(ref) == key(fast)
        assert scored_key(st_r['_scored']) == scored_key(st_g['_scored'])
        assert st_r['unique_lggs'] == st_g['unique_lggs']
        assert st_g['generalize_calls'] <= st_r['generalize_calls']
        # exact dedup variant: identical output, including names, scores and order
        st_d = {}
        ded = F.induce_tactics_grouped(eps, 3, min_score, list(ex), None, stats=st_d, dedup_slices=True)
        assert key(ded) == key(up)
        assert scored_key(st_d['_scored']) == scored_key(st_g['_scored'])


@pytest.mark.parametrize('seed', range(8))
def test_dedup_exact_order_with_duplicates(seed):
    rng = random.Random(100 + seed)
    base = [_rand_slice(rng, f'b{i}') for i in range(40)]
    ts = [Tactic(f't{i}', rng.choice(base).steps) for i in range(400)]  # heavy duplication
    lg_r = list(set(F.lggs_original(ts)))
    lg_d, occ = F._dedup_lggs_exact(ts, {})
    lg_d = list(set(lg_d))
    assert [(t.name, t.steps) for t in lg_r] == [(t.name, t.steps) for t in lg_d]
    for t in lg_r:
        assert occ(t) == sum(1 for s in ts if t.is_generalization_of(s)[0])

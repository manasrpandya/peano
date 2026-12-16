#!/usr/bin/env python3
"""Phase 2 functional validation of the five Khan-Academy domains.

For each domain: generate problems, enumerate legal arrows and outcomes,
run the original policy beam search with a random policy (the same policy
the trainer uses for iteration-0 searchers), and replay every found solution
step by step through the Peano environment to verify it formally.

Usage (from repo root):
    .venv/bin/python reproduction/validate_domains.py --out reproduction/results/validation
"""
import argparse
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'learning'))

import torch  # noqa: E402
from domain import make_domain  # noqa: E402
from policy import RandomPolicy  # noqa: E402
from solution import Solution  # noqa: E402

DOMAINS = ['subst-eval', 'comb-like', 'one-step-add-eq', 'one-step-mul-eq', 'two-step-eq']


def replay(domain, episode):
    'Replays an episode action by action; returns the list of (arrow, result, args).'
    problem = domain.start_derivation(episode.problem, episode.goal)
    sol = Solution.from_problem(problem)
    steps = []
    for i, a in enumerate(episode.actions):
        succ = sol.successors(domain)
        match = [s for s in succ if s.value == a]
        assert match, f'action {a!r} not legal at step {i}'
        sol = sol.push_action(match[0], domain)
        if i % 2 == 1:
            steps.append({'arrow': episode.actions[i - 1], 'result': a,
                          'arguments': match[0].arguments,
                          'n_legal_outcomes': len(succ)})
        else:
            steps.append({'arrow_choice': a, 'n_legal_arrows': len(succ)})
    done = domain.derivation_done(sol.derivation)
    return steps, done is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--max-nodes', type=int, default=1000)
    ap.add_argument('--max-depth', type=int, default=18)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    torch.manual_seed(0)
    policy = RandomPolicy()
    summary = {}
    traces_txt = []

    for dname in DOMAINS:
        d = make_domain(dname)
        t0 = time.time()
        solved, attempted, verified = 0, 0, 0
        example = None
        arrows_seen = set()

        for seed in range(args.n):
            p = d.generate_derivation(seed)
            sol = Solution.from_problem(p)
            arrows = sol.successors(d)
            arrows_seen.update(a.value for a in arrows)
            # Enumerate outcomes of each arrow on the initial state.
            n_outcomes = {a.value: len(sol.push_action(a, d).successors(d)) for a in arrows}

            ep = policy.beam_search(p, depth=args.max_depth,
                                    beam_size=math.ceil(args.max_nodes / args.max_depth),
                                    epsilon=0.0)
            attempted += 1
            if ep.success:
                solved += 1
                steps, ok = replay(d, ep)
                verified += int(ok)
                if example is None or len(ep.actions) > len(example['actions']):
                    example = {'seed': seed, 'problem': ep.problem, 'goal': ep.goal,
                               'actions': ep.actions, 'replay': steps,
                               'initial_arrows': [a.value for a in arrows],
                               'initial_outcome_counts': n_outcomes,
                               'formatted_final_state': ep.states[-1]}

        summary[dname] = {'attempted': attempted, 'solved_random_policy': solved,
                          'replay_verified': verified, 'seconds': time.time() - t0,
                          'legal_arrows': sorted(arrows_seen),
                          'example_problems': [d.generate_derivation(s).description
                                               for s in range(5)]}
        print(dname, summary[dname]['solved_random_policy'], '/', attempted,
              'verified', verified, f"{summary[dname]['seconds']:.1f}s", flush=True)

        if example:
            traces_txt.append(f'=== {dname} (seed {example["seed"]}) ===')
            traces_txt.append(f'Problem: {example["problem"]}    Goal: {example["goal"]}')
            traces_txt.append(f'Legal arrows at start: {example["initial_arrows"]}')
            k = 1
            for s in example['replay']:
                if 'result' in s:
                    traces_txt.append(f'  step {k}: apply {s["arrow"]:<10} args={s["arguments"]}'
                                      f'  =>  {s["result"]}   ({s["n_legal_outcomes"]} legal outcomes)')
                    k += 1
            traces_txt.append('Final formatted state seen by the policy:')
            traces_txt.append(example['formatted_final_state'])
            traces_txt.append('')
            with open(os.path.join(args.out, f'example-{dname}.json'), 'w') as f:
                json.dump(example, f, indent=1, default=str)

    with open(os.path.join(args.out, 'validation_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(args.out, 'example_traces.txt'), 'w') as f:
        f.write('\n'.join(traces_txt))


if __name__ == '__main__':
    main()

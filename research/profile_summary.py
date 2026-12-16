#!/usr/bin/env python3
"""Phase 2: profile of the original implementation from existing artifacts (no retraining).

Inputs: reproduction/runs/pilot_R*/metrics.jsonl (+ searcher timing files),
        results/induction_bench/replay_R2.json, results/tactic_costs/tactic_costs.json.
Output: results/profiling/profile.json and profile.md
"""
import collections
import glob
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(ROOT, 'learning'))
import tactic_induction_fast as F  # noqa: E402
import tactics as T  # noqa: E402
from domain import make_domain  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'profiling')
os.makedirs(OUT, exist_ok=True)
prof = {'iterations': [], 'signature_groups': {}}
md = ['# Profile of the original Peano implementation (from existing artifacts)\n']

md.append('## Wall-clock per training iteration (laptop RTX 2050, R1 and R2 sharing the GPU)\n')
md.append('| run | it | search+eval s | induction s (calls) | recompute negatives s | fit s | induction share |')
md.append('|---|---|---|---|---|---|---|')
for run in ['pilot_R1', 'pilot_R2']:
    for l in open(os.path.join(ROOT, 'reproduction', 'runs', run, 'metrics.jsonl')):
        d = json.loads(l)
        if 't_search_end' not in d:
            continue
        se = d['t_search_end'] - d['t_start']
        ind = sum(d.get('induce_calls_seconds') or [])
        neg = (d['t_negatives_end'] - d['t_induce_end']) if 't_negatives_end' in d else 0.0
        fit = d['t_fit_end'] - d['t_fit_start']
        tot = d['t_end'] - d['t_start']
        row = {'run': run, 'iteration': d['iteration'], 'search_eval_s': se, 'induction_s': ind,
               'induction_calls': len(d.get('induce_calls_seconds') or []), 'negatives_s': neg,
               'fit_s': fit, 'total_s': tot, 'induction_share': ind / tot,
               'train_solved': d['new_successes'], 'train_attempted': d['new_episodes']}
        prof['iterations'].append(row)
        md.append(f"| {run} | {d['iteration']} | {se:.0f} | {ind:.3f} ({row['induction_calls']}) | {neg:.2f} | {fit:.0f} | {100*ind/tot:.3f}% |")

md.append('\n## Searcher throughput (per-searcher timing files)\n')
for run in ['pilot_R1', 'pilot_R2']:
    for f in sorted(glob.glob(os.path.join(ROOT, 'reproduction', 'runs', run, 'rollouts', 'it*', '*.timing.json'))):
        t = json.load(open(f))
        md.append(f"- {run} it{t['iteration']} searcher{t['rank']} ({t['device']}): {t['solved']}/{t['attempted']} solved, "
                  f"{t['seconds']/max(1,t['attempted']):.2f} s/problem")

rep = json.load(open(os.path.join(ROOT, 'results', 'induction_bench', 'replay_R2.json')))
md.append('\n## Tactic induction on the real R2 induction inputs (exact replay)\n')
md.append('| it | call | slices | unique abstracted slices | signature groups | pairwise generalize (upstream) | of which rejected | pairs (grouped) | pairs (exact dedup) | occurrence checks upstream → dedup | selection identical |')
md.append('|---|---|---|---|---|---|---|---|---|---|---|')
for r in rep:
    for j, c in enumerate(r['calls']):
        rej = c['pairs_upstream'] - c['pairs_grouped']
        md.append(f"| {r['iteration']} | {j+1} | {c['n_slices']} | {c['n_unique_slices']} | {c['n_groups']} | {c['pairs_upstream']} | "
                  f"{rej} ({100*rej/max(1,c['pairs_upstream']):.0f}%) | {c['pairs_grouped']} | {c['pairs_dedup']} | "
                  f"{c['occ_calls_upstream']} → {c['occ_calls_dedup']} | {c['same_selection']} |")
    md.append(f"\nIteration {r['iteration']}: run's tactics == replayed: **{r['matches_run']}**")

# signature distribution on the last real input
run = os.path.join(ROOT, 'reproduction', 'runs', 'pilot_R2')
eps = pickle.load(open(f'{run}/episodes-3.pkl', 'rb'))
sl = F.build_slices(eps)
cnt = collections.Counter(F.signature(s) for s in sl)
uniq = collections.Counter(F.signature(s) for s in {s.steps: s for s in sl}.values())
prof['signature_groups']['R2-episodes-3'] = [{'signature': ' ; '.join('|'.join(a) for a in k), 'slices': v,
                                              'unique': uniq[k]} for k, v in cnt.most_common()]
md.append('\n## Signature groups (R2 episodes-3: %d slices)\n' % len(sl))
md.append('| arrow signature | slices | unique abstracted |')
md.append('|---|---|---|')
for g in prof['signature_groups']['R2-episodes-3'][:12]:
    md.append(f"| `{g['signature']}` | {g['slices']} | {g['unique']} |")

costs = json.load(open(os.path.join(ROOT, 'results', 'tactic_costs', 'tactic_costs.json')))
md.append('\n## Execution cost of candidate tactics (calibration: states of training solutions)\n')
md.append('| input | candidate | occurrences | U_orig | prim. calls / execution | outcomes when applicable | failure rate | ms |')
md.append('|---|---|---|---|---|---|---|---|')
for r in costs:
    for c in sorted(r['candidates'], key=lambda c: -c['u_orig'])[:5]:
        md.append(f"| {r['input']} | `{c['text']}` | {c['occ']} | {c['u_orig']:.1f} | {c['mean_prim_calls']:.2f} | "
                  f"{c['mean_outcomes_applicable']:.2f} | {c['fail_rate']:.2f} | {c['mean_ms']:.2f} |")

json.dump(prof, open(os.path.join(OUT, 'profile.json'), 'w'), indent=1)
open(os.path.join(OUT, 'profile.md'), 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))

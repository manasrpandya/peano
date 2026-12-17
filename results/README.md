# Final results and analysis

This directory holds everything produced for the final submission. Three categories are kept
strictly separate:

1. **Results reported by the original authors** (Poesia & Goodman 2023) — qualitative only;
   the paper has no numeric results table (see §1).
2. **Our reproduction results** — `results/reproduction/` (generated from `reproduction/runs/`).
3. **Our original experiments** — `results/induction_bench/`, `results/tactic_costs/`,
   `results/tactic_search/`, `results/offline_policy/`, `results/generalization/`,
   `results/profiling/`, `results/solution_probability/`.

All numeric tables are generated from raw files by scripts, never typed by hand:
`results/RESULTS_TABLES.md` (`research/summarize_results.py`),
`results/reproduction/summary.md` (`research/repro_summary.py`),
`results/profiling/profile.md` (`research/profile_summary.py`). Plots: `results/plots/`
(`research/make_plots.py`) and `results/reproduction/plots/` (`reproduction/analyze.py`).

---

## 1. What the paper reports (not our numbers)

Source: arXiv 2211.15864 (HTML, v1). The paper gives curves and qualitative statements, no tables:

| Paper item | Claim |
|---|---|
| Fig. 2a, §6.1 | Bare ConPoLe makes steady progress on sections 1–2 and eventually solves them; it stagnates on the three equation sections, solving only degenerate equations (e.g. `x+0=10`, `1×x+0=5`). |
| Fig. 2b, §7.2 | With tactic induction the agent "eventually solves all problems". |
| Fig. 7, §8.1 | The curriculum reconstructed from tactic dependencies has significantly fewer inversions w.r.t. the Khan Academy order than random orderings (100 sampled curricula, 99% bootstrap CIs). |
| Fig. 2c, §8.1 | A second-generation agent trained on the induced curriculum (3 blocks, advance at 90% training success) learns the last section significantly earlier. |
| §3, Fig. 6 | Random-policy probability of a one-step addition solution: ≈1e-12 with axioms only, 1.28e-6 with axioms + 18 learned tactics. |
| §7.1 | Tactic utility u(t) = m(t, S)·(\|t\|−1)/p(t); tactics above U_min are added. |

Stated configuration: 500 problems per training batch, character-level 2-layer bidirectional GRU,
states truncated to 200 characters. Iterations, search budget, evaluation sample sizes, seeds,
optimizer, U_min and compute are **not stated** in the paper; we use the released repository's
configuration (`learning/config/trainer.yaml`: 50 iterations, 5×50 = 250 problems/iteration,
beam search with 1000 nodes / depth 18, 3 tactics per iteration, min score 50, 2048 Adam steps
at lr 1e-3, eval seeds 0–99 per section).

## 2. Reproduction

Tables: `results/reproduction/summary.md` (per-iteration in-loop evaluation of R1, R2, R4, with
non-degenerate counts; post-hoc evaluations of final checkpoints on 100 problems/section).
Plots: `results/reproduction/plots/` (`learning_curves.png`, `domain_comparison.png`, ...).
Configuration and deviations: `REPRODUCTION.md`. Interpretation: `FINAL_HANDOFF.md` §2.

| paper item | our result | verdict |
|---|---|---|
| Fig. 2a: bare agent solves only degenerate equations | R1 checkpoint 33, 100 problems/section: 89, 95, 18, 30, 1; no non-degenerate equation solved in any evaluation (the one two-step success is `x·1+0=2`) | reproduced |
| Fig. 2b: tactic induction eventually solves all sections | R2 checkpoint 33, 100 problems/section: 99, 95, 100, 100, 76 | reproduced qualitatively (two-step 76%, not 100%) |
| Fig. 7: induced curriculum has fewer inversions than random | 4.75M (99% CI 4.24–5.31M) vs 7.17M (7.15–7.19M), max 14.33M | reproduced |
| Fig. 2c: 2nd-generation agent learns last section earlier | R4 never ahead of R2; checkpoint 21: 60/71/22 on the equation sections vs R2 100/100/76 at 33 (20/20, 20/20, 15/20 in-loop at 21) | not reproduced (1 seed) |
| Fig. 6: tactics raise random-policy solution probability | R2's final solutions are single tactic applications (log10 p ≈ −1.6) vs R1 (axioms) −2.6 to −6.2 | direction reproduced; not numerically comparable |

## 3. Original contribution C1 — exact, fast tactic induction

**Problem (measured).** Upstream `induce_tactics` compares every pair of candidate proof slices
(O(N²) `generalize` calls), materialises every resulting LGG before deduplicating it with a `set`,
and counts each unique LGG's occurrences against every slice (O(U·N)). With `accumulate=true`
the slice count grows with the run up to `MAX_SLICES = 10,000`.

**What we found when profiling.** (`results/profiling/profile.md`)
- In our runs (82–981 slices per call over 33 iterations of R2) induction is ≤ 0.8% of iteration
  time: search dominates.
  The optimisation therefore does **not** speed up our training runs; it removes a quadratic
  time *and memory* cost that grows with run length.
- 57–90% of pairs are rejected by `generalize` because their arrow sequences differ — but those
  rejections are cheap (first step), so skipping them only gives ≈1.1× (signature grouping).
- The real redundancy is **duplicate slices**: after `abstract_concrete_arguments`, slices that
  differ only in constants are identical. On the real induction inputs of the R2 run,
  133–256 slices collapse to only 9–23 distinct slices.

**Method.**
1. *Signature grouping (exact).* `t1.generalize(t2)` is non-`None` **iff** the two slices have the
   same arrow signature (same length, same arrow tuple at every step): argument unification never
   fails and result names are index-based. Pairs are therefore only formed inside a signature
   group, visited in the original (i, j) order.
2. *Order-preserving slice deduplication (exact).* One LGG per pair of distinct slices (plus the
   slice itself when it occurs ≥ 2 times), emitted in upstream's first-occurrence order:
   for distinct slices U, V with first occurrences f_U < f_V the first upstream pair is (f_U, f_V);
   for U with itself it is (f_U, second occurrence of U). Because inserting an element already
   present into a CPython `set` leaves the hash table unchanged (and `set(list)` does not presize),
   `list(set(lggs))` — and hence the stable sort's tie-breaking — depends only on this sequence of
   first occurrences. Occurrence counts become multiplicity-weighted sums over distinct slices of the
   same signature. Scoring, the existing-tactic filter, the stable sort by
   u = occ·(steps−1)/max(1, params), greedy independent selection and `min_score` run unchanged.

**Verification.** `learning/test_tactic_induction_fast.py` (31 tests, run under PYTHONHASHSEED
0/1/7/123): identical selected tactics (names and bodies), identical full scored candidate list in
identical order, versus the *untouched* upstream function, on every saved episode file of both
runs, with and without existing tactics, and on synthetic inputs with heavy duplication.
Replaying the exact inputs of all 61 induction calls of the 33-iteration R2 run gives identical
selections for upstream, grouped and dedup in every call and reproduces the tactics the run
actually induced at every iteration (`results/induction_bench/replay_R2_full.json`; the earlier
3-iteration replay is kept in `replay_R2.json`).

**Results.** (`results/RESULTS_TABLES.md` §C1, `results/plots/induction_runtime.png`,
`induction_memory.png`). At 4,000 slices: upstream 46.5 s median and ≈2.0 GB peak traced memory;
grouping 40.7 s (1.14×); grouping + dedup 0.17 s (≈270×) and 3.7 MB, identical selections at every
size. Dedup scales linearly (≈1 s at the 10,000-slice cap, measured on a CPU shared with training);
upstream at the cap was not run because its memory grows quadratically (≈2 GB at 4,000 slices).
Caveat: the benchmark inputs above 577 slices resample real episodes, which increases duplication;
the real-input replay (9–23 distinct out of 133–256) shows duplication is already heavy without
resampling.

Usage: `trainer.induction_impl=exact_dedup` (default `upstream`), or call
`tactic_induction_fast.induce_tactics_grouped(..., dedup_slices=True)` directly.

## 4. Original contribution C2 — compute-aware tactic selection (negative result)

**Hypothesis.** Compression utility ignores what a tactic costs during search: internal primitive
applications, number of outcomes the policy must rank (branching), failed applications.

**Measurement** (`research/tactic_costs.py`; calibration = intermediate states of *training*
solutions, never evaluation problems). For every candidate LGG of the real induction calls we
executed the tactic as beam search does and recorded primitive calls, outcomes and failures.
The compression winner `eval;rewrite` *is* the most expensive candidate (≈2.5–2.8 primitive calls
and ≈2.4–2.5 outcomes per successful application vs ≈1.1–1.3 for runners-up), but executing it costs
≈0.2 ms against ≈4.5 ms for one neural expansion, so execution cost is negligible in wall-clock terms.

**Selection analysis.** U_new = U_orig / (1 + α·max(0, prim_calls/steps − 1) + β·log2(1 + outcomes)),
α, β ∈ [0.01, 20]: the selected tactic never changes at iteration 1 or on R1 data, because the
released `min_score = 50` occurrence threshold — not the ranking — is the binding filter (only
the winner has ≥ 50 occurrences). At iteration 2 a strong execution penalty (α ≥ 6.85) removes
`tactic001` and nothing is selected. Hence matched end-to-end retraining with U_new would reproduce
the original runs exactly for every reasonable (α, β); we did not spend compute on it.

**Controlled counterfactual** (`research/tactic_search_ablation.py`, fixed random policy,
identical per-problem RNG, problem seeds 100–199 disjoint from training and evaluation): the
compression-selected tactic raises solved problems from 91 to 161 of 500 (subst-eval 30→80,
comb-like 15→36, McNemar p < 1e-6) at ≈+15% search time; the cheapest runner-up (`*1_id;rewrite`,
what a cost-dominated objective would prefer if the frequency filter were removed) reaches 104/500,
only helping one-step ×/÷ equations (28→36, p = 0.008). Conclusion: in Peano's algebra domains
compression is a good proxy for usefulness; our cost-aware objective is not supported.

## 5. Original contribution C3 — multi-positive contrastive policy learning (null result)

**Data check.** ConPoLe uses one positive (the action on the found solution) and all other
successors as negatives. Identical states recur only when the same problem is solved again
(760 distinct problems per 1,000 training draws): 9 of 458 R2 training states (27 of 558 with
R1's trajectories added) have more than one positive.

**Experiment** (`research/offline_policy.py`): offline training on fixed trajectories with the
released architecture and budget (2048 steps), problem-disjoint held-out split, 2×2 design
{single, multi-positive loss} × {R2 data, R2 + R1 trajectories rewritten with R2's tactics} plus a
no-solution-augmentation ablation; paired seeds. Results: `results/RESULTS_TABLES.md` §C3 and
`results/plots/offline_policy.png`. No condition differs significantly from the original
objective after correcting for the four comparisons (10 paired seeds; smallest p = 0.021 for
multi/R2+R1x, which is *lower* than the baseline; Bonferroni threshold 0.0125); the original
single-positive loss on R2 data has the highest mean held-out accuracy (65.0 ± 1.4%).
Removing solution augmentation lowers mean accuracy and greatly increases seed variance (one seed
collapses), consistent with augmentation acting as a regulariser, but is not significant at this
number of seeds. Limitation: offline next-action accuracy is a proxy; search success was not
measured for these models.

## 6. Generalization benchmark

`research/generalization.py`; table in `results/RESULTS_TABLES.md`. Seven families, 30 problems
each, zero overlap with any saved training or evaluation problem. A random policy with a large
budget (20k nodes × 3 restarts) establishes solvability; agents search with the training budget
(1000 nodes) and a 2.5 GB per-problem memory guard (`research/memguard.py`; aborted problems count
as failures and are reported). The tactic agents transfer to larger constants and deeper nesting
(R2: 30/30 on both) but not to reordered equations (`8+x=2`, `8=x/-1`, `8-2x=4`: 0/30 for R2).
Two of the reordered families are also unsolved by the random search, i.e. hard in Peano's axiom
set; on `8+x=2` (random: 7/30) the tactic agents do worse than random search (R2 0/30, R4 3/30), while R1 solves 8/30, all of the degenerate form `0+x=k`. The learned tactics
fit the surface form of the training distribution.

# Limitations of the preliminary reproduction

1. **Reduced budget — preliminary, not a full reproduction.** Fewer iterations than the released 50
   (we stop at the deadline) and 20 instead of 100 evaluation problems per domain. With n = 20 a
   success rate has a 95% interval of roughly ±20 percentage points near 50%; differences smaller
   than that are not meaningful.
2. **One seed per condition.** The paper's curves are also single runs, but we cannot separate
   method effects from run-to-run variance yet.
3. **Problems per iteration.** We follow the released config (250); the paper text says batches of 500.
4. **Hardware-bound.** The GRU is evaluated once per beam node, which saturates the laptop GPU with a
   single process; R1 and R2 share it, so wall-clock times are not comparable to the paper's.
5. **Not bit-exact.** Search mixes CPU and GPU arithmetic; restoring from a checkpoint does not restore
   random-number-generator state. Results are statistically, not bitwise, reproducible.
6. **Paper vs code ambiguity.** The paper (v1) gives no iteration counts, eval sizes or numbers for its
   learning curves, only qualitative statements; we therefore compare trends, not exact values.
7. **Not yet done:** R3 (curriculum reconstruction and comparison with random orderings) and R4
   (second-generation agent on the induced curriculum). The curriculum script needed fixes for the
   5-domain setting (patch 03) and needs a finished R2 run.
8. **Confound inherited from the original code:** turning tactic induction off also turns off the
   recomputation of contrastive negatives, so R1 vs R2 differs slightly in training data even before
   any tactic exists (7 of 142 steps at iteration 0). We report rather than "fix" it, to reproduce the
   released comparison.

# Full-budget runs on free cloud GPUs (prepared, not yet executed)

`setup_and_run.sh R1 /kaggle/working/peano-repro` (then R2 in a second session/notebook) runs the
**released configuration** (50 iterations, 5 searchers × 50 problems, eval seeds 0–99, beam 1000/18,
2048 gradient steps) plus our seeding/instrumentation patches. Each iteration writes a checkpoint, so a
run can be continued in the next session by re-running the same command on the same directory
(copy the run directory to persistent storage first). Upload `reproduction/patches/` with the script.

Expected cost (from our laptop measurements, NOT verified on cloud hardware): the policy network is
latency-bound (one small GRU call per beam node), so a T4/P100 may be only modestly faster per
process than the RTX 2050; the gain comes from more RAM (5 parallel searchers) and 2 GPUs on Kaggle.
Measure one iteration before committing a full session.

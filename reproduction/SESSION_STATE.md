# Session state (written 2026-12-16 ~23:00 EAT, before context compaction)

Read with: results/README.md, REPRODUCTION.md, results/RESULTS_TABLES.md, results/reproduction/summary.md.

## Deadline / permissions
- Final submission & presentation 2026-12-18. User approved local RTX 2050 use until 2026-12-17 ~18:00.
- No paid compute (Modal) without permission. Kaggle GPU/CPU kernels sat QUEUED for hours (max 2 concurrent
  batch GPU sessions, queued ones count). Backup kernel `manasrajanpandya/peano-eval-ckpt3` (eval of 3.pt, seeds 0-100) still queued; delete it if it never matters.
- Public fork: https://github.com/manasrpandya/peano (branch `reproduction` = default). Push with
  `git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push fork reproduction`
  (remote `fork` is HTTPS; SSH not set up). Commits use the GitHub no-reply email
  149749384+manasrpandya@users.noreply.github.com (personal email must not be published):
  run future commits with `-c user.name="Manas Pandya" -c user.email=149749384+manasrpandya@users.noreply.github.com`.
- User asked: no final slides/report yet (requested separately).

## Running now
- Local training R1 (pilot_R1, induce_tactics=false) + R2 (pilot_R2, true), resumed 17:45 Dec 16 from 3.pt,
  identical config: seed 0, 1 searcher x 250 problems/iter, gpus=[0,0], eval seeds 0-19.
  At ~22:45: R1 ckpt 0..6 (~37 min/iter), R2 ckpt 0..8 (~15 min/iter, 9 tactics).
- `reproduction/stop_trainers_at.sh "2026-12-17 15:30"` (nohup) stops trainer process trees then.
- CPU throttle on owner request (via ATS session): all Peano procs nice 19 + pinned to cores 2-3;
  `reproduction/restore_affinity_at.sh "2026-12-16 23:00"` restores all cores.
- Watcher logging reproduction/results/thermal_log.csv (GPU/CPU temp, avail memory). Earlier a
  memory-pressure reaper killed background shell tasks: don't rely on them; trainers are nohup'd.
- ATS (another project, Claude session "ladder-engine-g2-freeze-audit") shares the laptop & Kaggle; coordinate via SendMessage.

## Findings so far (details in results/README.md)
- Reproduction: R2 solves NON-degenerate one-step +/- equations (6/20) from eval it 6 on; R1 only degenerate
  (x+0=k, 1*x=k) — matches paper's qualitative claim. Two-step: 0 for both so far.
- C1 exact fast induction: ~270x faster, 2 GB -> 3.7 MB at 4000 slices, identical output (31 tests).
  Induction <0.04% of iteration time at our scale: no end-to-end training speedup claim.
- C2 compute-aware selection: negative (min_score=50 threshold binds; compression-selected tactic is most useful).
- C3 multi-positive ConPoLe: null (5 GPU seeds). Seeds 5-9 still TO RUN on GPU (CPU run was stopped).
- R3 prelim (2 tactics): induced order has MORE inversions than random (degenerate tactic set) — rerun on final R2.
- Generalization solvability: all 7 families done (results/generalization/solvability*.json).

## TODO after 15:30 Dec 17 (GPU free), in order
1. Final common checkpoint K = min(last ckpt R1, R2). Post-hoc eval 100 seeds/section for R1 K and R2 K
   (and R2's last ckpt separately), concurrently:
   `.venv/bin/python reproduction/eval_checkpoint.py --run reproduction/runs/pilot_R1 --checkpoint K --seeds 0 100`
2. Generalization agents: `cd learning && ../.venv/bin/python ../research/generalization.py eval --out ../results/generalization --agent R1=../reproduction/runs/pilot_R1:K --agent R2=../reproduction/runs/pilot_R2:K`
3. Offline policy seeds 5-9 on GPU: `cd learning && PYTHONHASHSEED=0 ../.venv/bin/python ../research/offline_policy.py --out ../results/offline_policy --seeds 5 6 7 8 9`
4. R3 on final R2: curriculum.py (command in REPRODUCTION.md §4), into results/r3/.
5. Solution probabilities: `research/solution_probability.py --k1 <R1 last eval it> --k2 <R2 last eval it>`.
6. `reproduction/analyze.py --runs R1=... R2=... --out results/reproduction/plots`; `research/repro_summary.py`;
   `research/summarize_results.py`; `research/make_plots.py`; `research/profile_summary.py`.
7. Update results/README.md §2/§5/§6 with final numbers (check C3 text: "single/R2 has highest mean" must still hold),
   REPRODUCTION.md status + reproduction matrix (R1, R2 reduced-budget done; R3 done-on-reduced; R4 second-gen
   NOT done; Fig.6 probability statistic), then write FINAL_HANDOFF.md (Phase 9: paper summary, what reproduced,
   contributions, formulas, plots, limitations, likely professor Q&A, resume bullets backed by results).
8. Commit (no-reply identity) and push to the fork.

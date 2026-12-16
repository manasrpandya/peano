# Experiment configurations

All runs use upstream commit `103c7d1` plus our patches (`reproduction/patches/`), which change
**no** mathematics, network, loss, search or tactic-scoring code (see `REPRODUCTION.md` §2).

## Shared by R1 and R2 (identical)

| Setting | Value | Same as released config? |
|---|---|---|
| Training domain | `mix(subst-eval, comb-like, one-step-add-eq, one-step-mul-eq, two-step-eq)` (uniform) | yes |
| Training problem seeds | drawn from [500, 1 000 000), deterministic schedule keyed by (seed=0, iteration, searcher) — R1 and R2 attempt exactly the same problems | distribution yes; schedule is ours |
| Problems attempted per iteration | 250 (iterations 0–1: 2 searchers × 125; from iteration 2: 1 searcher × 250) | total yes (released: 5 × 50; paper text: 500) |
| Search | policy beam search, 1000 nodes, depth 18 → beam 56, ε = 0.1 (training), ε = 0 (evaluation) | yes |
| Model | char-level bidirectional GRU, embedding 64, hidden 256, 2 layers (2,473,985 parameters; 1,948,160 used) | yes |
| Initial weights | `torch.manual_seed(0)` — identical in R1 and R2 | seeding is ours |
| Loss / optimiser | contrastive softmax cross-entropy, Adam lr 1e-3, batch 1, 2048 steps per iteration, fresh Adam each iteration, all episodes accumulated | yes |
| Augmentation | solution augmentation p = 0.5, rate 0.5 | yes |
| Evaluation problems | seeds **0–19** of each of the 5 domains (100 problems), same for R1 and R2, evaluated at the start of every iteration (i.e. on the previous checkpoint) | **reduced** (released: 0–99) |
| Iterations | up to 50; compared at the last iteration both runs completed | **reduced in practice** |
| Hardware | iterations 0–1: trainer + searcher 1 on RTX 2050, searcher 0 on CPU; from iteration 2: everything on the RTX 2050 (CPU searcher was 2× slower and became the bottleneck). Both runs share the laptop concurrently | — |
| Determinism | per-searcher torch seed (found necessary: torch seeds each new process randomly, REPRODUCTION.md §2 item 7b) + `PYTHONHASHSEED=0`; verified identical iteration-0 episodes and evaluations in R1 and R2 | ours |

## Differences between conditions

| | R1 — bare agent | R2 — tactic induction |
|---|---|---|
| `trainer.induce_tactics` | `false` | `true` (3 rounds / iteration, occurrence threshold 50) |
| Run directory | `reproduction/runs/pilot_R1` | `reproduction/runs/pilot_R2` |

Exact commands: `reproduction/runs/pilot_R*/commands.log`; resolved Hydra config:
`reproduction/runs/pilot_R*/.hydra/config.yaml`.

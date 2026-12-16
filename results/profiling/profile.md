# Profile of the original Peano implementation (from existing artifacts)

## Wall-clock per training iteration (laptop RTX 2050, R1 and R2 sharing the GPU)

| run | it | search+eval s | induction s (calls) | recompute negatives s | fit s | induction share |
|---|---|---|---|---|---|---|
| pilot_R1 | 0 | 759 | 0.000 (0) | 0.00 | 78 | 0.000% |
| pilot_R1 | 1 | 3266 | 0.000 (0) | 0.00 | 27 | 0.000% |
| pilot_R1 | 2 | 2545 | 0.000 (0) | 0.00 | 79 | 0.000% |
| pilot_R1 | 3 | 2126 | 0.000 (0) | 0.00 | 29 | 0.000% |
| pilot_R2 | 0 | 759 | 0.006 (1) | 0.02 | 77 | 0.001% |
| pilot_R2 | 1 | 3346 | 0.156 (2) | 0.09 | 72 | 0.005% |
| pilot_R2 | 2 | 2173 | 0.211 (2) | 0.13 | 52 | 0.009% |
| pilot_R2 | 3 | 2110 | 0.795 (1) | 2.48 | 52 | 0.037% |

## Searcher throughput (per-searcher timing files)

- pilot_R1 it0 searcher0 (cpu): 16/125 solved, 0.46 s/problem
- pilot_R1 it0 searcher1 (0): 16/125 solved, 0.48 s/problem
- pilot_R1 it1 searcher0 (cpu): 31/125 solved, 26.10 s/problem
- pilot_R1 it1 searcher1 (0): 31/125 solved, 12.54 s/problem
- pilot_R1 it2 searcher0 (0): 59/250 solved, 10.17 s/problem
- pilot_R1 it3 searcher0 (0): 69/250 solved, 8.45 s/problem
- pilot_R2 it0 searcher0 (cpu): 16/125 solved, 0.47 s/problem
- pilot_R2 it0 searcher1 (0): 16/125 solved, 0.48 s/problem
- pilot_R2 it1 searcher0 (cpu): 31/125 solved, 26.74 s/problem
- pilot_R2 it1 searcher1 (0): 33/125 solved, 12.73 s/problem
- pilot_R2 it2 searcher0 (0): 92/250 solved, 8.68 s/problem
- pilot_R2 it3 searcher0 (0): 84/250 solved, 8.43 s/problem

## Tactic induction on the real R2 induction inputs (exact replay)

| it | call | slices | unique abstracted slices | signature groups | pairwise generalize (upstream) | of which rejected | pairs (grouped) | pairs (exact dedup) | occurrence checks upstream → dedup | selection identical |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 133 | 9 | 7 | 8778 | 5029 (57%) | 3749 | 8 | 931 → 11 | True |
| 1 | 2 | 82 | 10 | 8 | 3321 | 2486 (75%) | 835 | 8 | 492 → 8 | True |

Iteration 1: run's tactics == replayed: **True**
| 2 | 1 | 230 | 19 | 16 | 26335 | 21022 (80%) | 5313 | 18 | 3450 → 19 | True |
| 2 | 2 | 140 | 18 | 15 | 9730 | 8422 (87%) | 1308 | 17 | 1960 → 18 | True |

Iteration 2: run's tactics == replayed: **True**
| 3 | 1 | 256 | 23 | 19 | 32640 | 29275 (90%) | 3365 | 22 | 4608 → 24 | True |

Iteration 3: run's tactics == replayed: **True**

## Signature groups (R2 episodes-3: 256 slices)

| arrow signature | slices | unique abstracted |
|---|---|---|
| `*1_id ; rewrite` | 48 | 2 |
| `/1_id ; rewrite` | 38 | 2 |
| `rewrite ; tactic000` | 31 | 1 |
| `tactic001 ; tactic000` | 26 | 1 |
| `+0_id ; rewrite` | 20 | 2 |
| `+-_assoc ; rewrite` | 20 | 1 |
| `+-_assoc ; rewrite ; tactic000` | 19 | 1 |
| `*_comm ; rewrite` | 12 | 1 |
| `-+_assoc ; rewrite` | 11 | 1 |
| `-+_assoc ; rewrite ; tactic000` | 11 | 1 |
| `+-_assoc ; tactic000` | 4 | 1 |
| `-0_id ; rewrite` | 3 | 1 |

## Execution cost of candidate tactics (calibration: states of training solutions)

| input | candidate | occurrences | U_orig | prim. calls / execution | outcomes when applicable | failure rate | ms |
|---|---|---|---|---|---|---|---|
| R2-it1-call1 | `?0 <- eval ?a@*; ?1 <- rewrite ?0, ?a@*` | 81 | 81.0 | 2.45 | 2.38 | 0.40 | 0.17 |
| R2-it1-call1 | `?0 <- eval ?a@*; ?1 <- rewrite ?0, ?b@*` | 82 | 41.0 | 2.45 | 2.73 | 0.40 | 0.25 |
| R2-it1-call1 | `?0 <- *1_id ?a@*; ?1 <- rewrite ?0, ?a@*` | 17 | 17.0 | 1.31 | 1.15 | 0.73 | 0.09 |
| R2-it1-call1 | `?0 <- /1_id ?a@*; ?1 <- rewrite ?0, ?a@*` | 17 | 17.0 | 1.17 | 1.00 | 0.83 | 0.08 |
| R2-it1-call1 | `?0 <- *1_id ?a@*; ?1 <- rewrite ?0, ?b@*` | 24 | 12.0 | 1.31 | 2.37 | 0.73 | 0.11 |
| R2-it2-call1 | `?0 <- tactic000 ?a; ?1 <- tactic000 ?0` | 90 | 90.0 | 3.59 | 1.35 | 0.65 | 0.31 |
| R2-it2-call1 | `?0 <- tactic000 ?a; ?1 <- tactic000 ?0; ?2 <- tactic000 ?1` | 15 | 30.0 | 4.53 | 1.00 | 0.84 | 0.38 |
| R2-it2-call1 | `?0 <- *1_id ?a@*; ?1 <- rewrite ?0, ?a@*` | 27 | 27.0 | 1.29 | 1.00 | 0.71 | 0.10 |
| R2-it2-call1 | `?0 <- /1_id ?a@*; ?1 <- rewrite ?0, ?a@*` | 23 | 23.0 | 1.31 | 1.00 | 0.72 | 0.10 |
| R2-it2-call1 | `?0 <- *1_id ?a@*; ?1 <- rewrite ?0, ?b@*` | 38 | 19.0 | 1.29 | 2.64 | 0.71 | 0.12 |
| R2-it3-call1 | `?0 <- +-_assoc ?a@*; ?1 <- rewrite ?0, ?a@*; ?2 <- tactic000 ?1` | 19 | 38.0 | 1.12 | 1.00 | 0.96 | 0.07 |
| R2-it3-call1 | `?0 <- /1_id ?a@*; ?1 <- rewrite ?0, ?a@*` | 36 | 36.0 | 1.17 | 1.00 | 0.83 | 0.08 |
| R2-it3-call1 | `?0 <- *1_id ?a@*; ?1 <- rewrite ?0, ?a@*` | 31 | 31.0 | 1.31 | 1.00 | 0.69 | 0.10 |
| R2-it3-call1 | `?0 <- tactic001 ?a; ?1 <- tactic000 ?0` | 26 | 26.0 | 3.44 | 1.00 | 0.88 | 0.29 |
| R2-it3-call1 | `?0 <- *1_id ?a@*; ?1 <- rewrite ?0, ?b@*` | 48 | 24.0 | 1.31 | 2.52 | 0.69 | 0.12 |
| R1-ep3-from-scratch | `?0 <- eval ?a@*; ?1 <- rewrite ?0, ?a@*` | 192 | 192.0 | 2.81 | 2.53 | 0.30 | 0.22 |
| R1-ep3-from-scratch | `?0 <- eval ?a@*; ?1 <- rewrite ?0, ?b@*` | 197 | 98.5 | 2.81 | 2.87 | 0.30 | 0.32 |
| R1-ep3-from-scratch | `?0 <- /1_id ?a@*; ?1 <- rewrite ?0, ?a@*` | 33 | 33.0 | 1.16 | 1.00 | 0.87 | 0.08 |
| R1-ep3-from-scratch | `?0 <- *1_id ?a@*; ?1 <- rewrite ?0, ?a@*` | 30 | 30.0 | 1.27 | 1.18 | 0.77 | 0.09 |
| R1-ep3-from-scratch | `?0 <- *1_id ?a@*; ?1 <- rewrite ?0, ?b@*` | 48 | 24.0 | 1.27 | 2.76 | 0.77 | 0.10 |

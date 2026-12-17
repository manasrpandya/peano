# Profile of the original Peano implementation (from existing artifacts)

## Wall-clock per training iteration (laptop RTX 2050, R1 and R2 sharing the GPU)

| run | it | search+eval s | induction s (calls) | recompute negatives s | fit s | induction share |
|---|---|---|---|---|---|---|
| pilot_R1 | 0 | 759 | 0.000 (0) | 0.00 | 78 | 0.000% |
| pilot_R1 | 1 | 3266 | 0.000 (0) | 0.00 | 27 | 0.000% |
| pilot_R1 | 2 | 2545 | 0.000 (0) | 0.00 | 79 | 0.000% |
| pilot_R1 | 3 | 2126 | 0.000 (0) | 0.00 | 29 | 0.000% |
| pilot_R1 | 4 | 2036 | 0.000 (0) | 0.00 | 83 | 0.000% |
| pilot_R1 | 5 | 2545 | 0.000 (0) | 0.00 | 55 | 0.000% |
| pilot_R1 | 6 | 2160 | 0.000 (0) | 0.00 | 55 | 0.000% |
| pilot_R1 | 7 | 2602 | 0.000 (0) | 0.00 | 66 | 0.000% |
| pilot_R1 | 8 | 2315 | 0.000 (0) | 0.00 | 64 | 0.000% |
| pilot_R1 | 9 | 2089 | 0.000 (0) | 0.00 | 53 | 0.000% |
| pilot_R1 | 10 | 2224 | 0.000 (0) | 0.00 | 56 | 0.000% |
| pilot_R1 | 11 | 2173 | 0.000 (0) | 0.00 | 51 | 0.000% |
| pilot_R1 | 12 | 1916 | 0.000 (0) | 0.00 | 65 | 0.000% |
| pilot_R1 | 13 | 2671 | 0.000 (0) | 0.00 | 78 | 0.000% |
| pilot_R1 | 14 | 1894 | 0.000 (0) | 0.00 | 58 | 0.000% |
| pilot_R1 | 15 | 2641 | 0.000 (0) | 0.00 | 90 | 0.000% |
| pilot_R1 | 16 | 2815 | 0.000 (0) | 0.00 | 90 | 0.000% |
| pilot_R1 | 17 | 2723 | 0.000 (0) | 0.00 | 58 | 0.000% |
| pilot_R1 | 18 | 2589 | 0.000 (0) | 0.00 | 92 | 0.000% |
| pilot_R1 | 19 | 2348 | 0.000 (0) | 0.00 | 85 | 0.000% |
| pilot_R1 | 20 | 2547 | 0.000 (0) | 0.00 | 54 | 0.000% |
| pilot_R1 | 21 | 2182 | 0.000 (0) | 0.00 | 59 | 0.000% |
| pilot_R1 | 22 | 2856 | 0.000 (0) | 0.00 | 81 | 0.000% |
| pilot_R1 | 23 | 2009 | 0.000 (0) | 0.00 | 31 | 0.000% |
| pilot_R1 | 24 | 1223 | 0.000 (0) | 0.00 | 31 | 0.000% |
| pilot_R1 | 25 | 1102 | 0.000 (0) | 0.00 | 31 | 0.000% |
| pilot_R1 | 26 | 6577 | 0.000 (0) | 0.00 | 57 | 0.000% |
| pilot_R1 | 27 | 2029 | 0.000 (0) | 0.00 | 41 | 0.000% |
| pilot_R1 | 28 | 2102 | 0.000 (0) | 0.00 | 51 | 0.000% |
| pilot_R1 | 29 | 1668 | 0.000 (0) | 0.00 | 50 | 0.000% |
| pilot_R1 | 30 | 1731 | 0.000 (0) | 0.00 | 38 | 0.000% |
| pilot_R1 | 31 | 1395 | 0.000 (0) | 0.00 | 36 | 0.000% |
| pilot_R1 | 32 | 1521 | 0.000 (0) | 0.00 | 37 | 0.000% |
| pilot_R1 | 33 | 1454 | 0.000 (0) | 0.00 | 36 | 0.000% |
| pilot_R2 | 0 | 759 | 0.006 (1) | 0.02 | 77 | 0.001% |
| pilot_R2 | 1 | 3346 | 0.156 (2) | 0.09 | 72 | 0.005% |
| pilot_R2 | 2 | 2173 | 0.211 (2) | 0.13 | 52 | 0.009% |
| pilot_R2 | 3 | 2110 | 0.795 (1) | 2.48 | 52 | 0.037% |
| pilot_R2 | 4 | 1636 | 0.556 (2) | 0.41 | 55 | 0.033% |
| pilot_R2 | 5 | 2033 | 1.154 (3) | 0.60 | 53 | 0.055% |
| pilot_R2 | 6 | 1452 | 1.049 (3) | 0.90 | 80 | 0.068% |
| pilot_R2 | 7 | 1575 | 0.612 (2) | 1.09 | 54 | 0.037% |
| pilot_R2 | 8 | 812 | 0.317 (1) | 0.93 | 94 | 0.035% |
| pilot_R2 | 9 | 1651 | 0.926 (2) | 1.43 | 52 | 0.054% |
| pilot_R2 | 10 | 1592 | 2.492 (3) | 2.40 | 53 | 0.151% |
| pilot_R2 | 11 | 649 | 2.339 (1) | 3.55 | 52 | 0.331% |
| pilot_R2 | 12 | 1478 | 3.410 (3) | 4.00 | 50 | 0.221% |
| pilot_R2 | 13 | 916 | 4.714 (3) | 7.47 | 65 | 0.472% |
| pilot_R2 | 14 | 1066 | 2.535 (2) | 5.79 | 50 | 0.225% |
| pilot_R2 | 15 | 890 | 3.485 (2) | 11.24 | 68 | 0.357% |
| pilot_R2 | 16 | 1138 | 3.589 (3) | 8.72 | 49 | 0.297% |
| pilot_R2 | 17 | 336 | 1.589 (2) | 10.47 | 49 | 0.398% |
| pilot_R2 | 18 | 550 | 1.487 (1) | 19.50 | 64 | 0.234% |
| pilot_R2 | 19 | 544 | 0.674 (1) | 9.39 | 77 | 0.107% |
| pilot_R2 | 20 | 221 | 1.761 (2) | 10.37 | 49 | 0.619% |
| pilot_R2 | 21 | 199 | 1.419 (2) | 11.35 | 49 | 0.541% |
| pilot_R2 | 22 | 242 | 2.358 (3) | 11.66 | 49 | 0.760% |
| pilot_R2 | 23 | 138 | 0.637 (1) | 12.98 | 49 | 0.318% |
| pilot_R2 | 24 | 397 | 1.767 (2) | 16.37 | 97 | 0.342% |
| pilot_R2 | 25 | 404 | 1.693 (2) | 17.02 | 101 | 0.321% |
| pilot_R2 | 26 | 352 | 1.031 (2) | 15.81 | 72 | 0.232% |
| pilot_R2 | 27 | 303 | 0.574 (1) | 15.06 | 68 | 0.148% |
| pilot_R2 | 28 | 294 | 0.871 (2) | 15.94 | 74 | 0.225% |
| pilot_R2 | 29 | 239 | 0.320 (1) | 16.82 | 68 | 0.099% |
| pilot_R2 | 30 | 397 | 0.525 (1) | 17.60 | 75 | 0.107% |
| pilot_R2 | 31 | 268 | 0.522 (1) | 18.43 | 73 | 0.145% |
| pilot_R2 | 32 | 289 | 0.537 (1) | 19.48 | 74 | 0.140% |
| pilot_R2 | 33 | 239 | 0.535 (1) | 20.37 | 48 | 0.173% |

## Searcher throughput (per-searcher timing files)

- pilot_R1 it0 searcher0 (cpu): 16/125 solved, 0.46 s/problem
- pilot_R1 it0 searcher1 (0): 16/125 solved, 0.48 s/problem
- pilot_R1 it1 searcher0 (cpu): 31/125 solved, 26.10 s/problem
- pilot_R1 it1 searcher1 (0): 31/125 solved, 12.54 s/problem
- pilot_R1 it10 searcher0 (0): 97/250 solved, 8.87 s/problem
- pilot_R1 it11 searcher0 (0): 110/250 solved, 8.67 s/problem
- pilot_R1 it12 searcher0 (0): 101/250 solved, 7.64 s/problem
- pilot_R1 it13 searcher0 (0): 126/250 solved, 10.67 s/problem
- pilot_R1 it14 searcher0 (0): 121/250 solved, 7.57 s/problem
- pilot_R1 it15 searcher0 (0): 108/250 solved, 10.56 s/problem
- pilot_R1 it16 searcher0 (0): 96/250 solved, 11.25 s/problem
- pilot_R1 it17 searcher0 (0): 102/250 solved, 10.88 s/problem
- pilot_R1 it18 searcher0 (0): 101/250 solved, 10.35 s/problem
- pilot_R1 it19 searcher0 (0): 119/250 solved, 9.38 s/problem
- pilot_R1 it2 searcher0 (0): 59/250 solved, 10.17 s/problem
- pilot_R1 it20 searcher0 (0): 118/250 solved, 10.18 s/problem
- pilot_R1 it21 searcher0 (0): 112/250 solved, 8.72 s/problem
- pilot_R1 it22 searcher0 (0): 106/250 solved, 11.42 s/problem
- pilot_R1 it23 searcher0 (0): 118/250 solved, 8.03 s/problem
- pilot_R1 it24 searcher0 (0): 110/250 solved, 4.88 s/problem
- pilot_R1 it25 searcher0 (0): 121/250 solved, 4.40 s/problem
- pilot_R1 it26 searcher0 (0): 114/250 solved, 26.30 s/problem
- pilot_R1 it27 searcher0 (0): 118/250 solved, 8.10 s/problem
- pilot_R1 it28 searcher0 (0): 107/250 solved, 8.40 s/problem
- pilot_R1 it29 searcher0 (0): 122/250 solved, 6.66 s/problem
- pilot_R1 it3 searcher0 (0): 69/250 solved, 8.45 s/problem
- pilot_R1 it30 searcher0 (0): 101/250 solved, 6.92 s/problem
- pilot_R1 it31 searcher0 (0): 124/250 solved, 5.57 s/problem
- pilot_R1 it32 searcher0 (0): 96/250 solved, 6.08 s/problem
- pilot_R1 it33 searcher0 (0): 118/250 solved, 5.81 s/problem
- pilot_R1 it4 searcher0 (0): 98/250 solved, 8.14 s/problem
- pilot_R1 it5 searcher0 (0): 93/250 solved, 10.17 s/problem
- pilot_R1 it6 searcher0 (0): 123/250 solved, 8.63 s/problem
- pilot_R1 it7 searcher0 (0): 119/250 solved, 10.40 s/problem
- pilot_R1 it8 searcher0 (0): 95/250 solved, 9.25 s/problem
- pilot_R1 it9 searcher0 (0): 97/250 solved, 8.33 s/problem
- pilot_R2 it0 searcher0 (cpu): 16/125 solved, 0.47 s/problem
- pilot_R2 it0 searcher1 (0): 16/125 solved, 0.48 s/problem
- pilot_R2 it1 searcher0 (cpu): 31/125 solved, 26.74 s/problem
- pilot_R2 it1 searcher1 (0): 33/125 solved, 12.73 s/problem
- pilot_R2 it10 searcher0 (0): 172/250 solved, 6.36 s/problem
- pilot_R2 it12 searcher0 (0): 190/250 solved, 5.88 s/problem
- pilot_R2 it13 searcher0 (0): 205/250 solved, 3.64 s/problem
- pilot_R2 it14 searcher0 (0): 205/250 solved, 4.24 s/problem
- pilot_R2 it15 searcher0 (0): 202/250 solved, 3.54 s/problem
- pilot_R2 it16 searcher0 (0): 216/250 solved, 4.52 s/problem
- pilot_R2 it17 searcher0 (0): 239/250 solved, 1.32 s/problem
- pilot_R2 it18 searcher0 (0): 228/250 solved, 2.18 s/problem
- pilot_R2 it19 searcher0 (0): 227/250 solved, 2.15 s/problem
- pilot_R2 it2 searcher0 (0): 92/250 solved, 8.68 s/problem
- pilot_R2 it20 searcher0 (0): 241/250 solved, 0.87 s/problem
- pilot_R2 it21 searcher0 (0): 237/250 solved, 0.78 s/problem
- pilot_R2 it22 searcher0 (0): 234/250 solved, 0.96 s/problem
- pilot_R2 it23 searcher0 (0): 243/250 solved, 0.54 s/problem
- pilot_R2 it24 searcher0 (0): 229/250 solved, 1.58 s/problem
- pilot_R2 it25 searcher0 (0): 230/250 solved, 1.60 s/problem
- pilot_R2 it26 searcher0 (0): 229/250 solved, 1.40 s/problem
- pilot_R2 it27 searcher0 (0): 230/250 solved, 1.20 s/problem
- pilot_R2 it28 searcher0 (0): 234/250 solved, 1.17 s/problem
- pilot_R2 it29 searcher0 (0): 232/250 solved, 0.95 s/problem
- pilot_R2 it3 searcher0 (0): 84/250 solved, 8.43 s/problem
- pilot_R2 it30 searcher0 (0): 223/250 solved, 1.58 s/problem
- pilot_R2 it31 searcher0 (0): 231/250 solved, 1.06 s/problem
- pilot_R2 it32 searcher0 (0): 233/250 solved, 1.15 s/problem
- pilot_R2 it33 searcher0 (0): 227/250 solved, 0.95 s/problem
- pilot_R2 it4 searcher0 (0): 111/250 solved, 6.54 s/problem
- pilot_R2 it5 searcher0 (0): 112/250 solved, 8.12 s/problem
- pilot_R2 it6 searcher0 (0): 137/250 solved, 5.80 s/problem
- pilot_R2 it7 searcher0 (0): 132/250 solved, 6.29 s/problem
- pilot_R2 it9 searcher0 (0): 146/250 solved, 6.59 s/problem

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

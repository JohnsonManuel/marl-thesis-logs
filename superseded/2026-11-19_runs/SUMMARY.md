# Experiment record: 2026-11-19

Two complete sets of runs, archived together because they share a conclusion:
**neither set supports any claim about the shared exploration memory.** In each
case a configuration fault outside the mechanism confounds the comparison.

Both faults are single-flag deviations from the configuration the published
results used. Nothing here indicates a problem with the mechanism's design; it
indicates the mechanism was never actually exercised.

---

## Set A: MAPPO on the TikiLab cluster (Slurm array 321)

9 runs, 3 maps x 3 arms, seed 1, dense reward, 10,050,000 steps each.
All 9 jobs returned `COMPLETED` with exit code `0:0`. Total ~22.5 h.

### Result

| Task | Arm | Map | Last-10 mean | Best |
|---|---|---|---|---|
| 321_1 | baseline | 3m | 0.1520 | 0.9800 |
| 321_2 | all features | 3m | 0.3347 | 0.9667 |
| 321_3 | chosen features | 3m | 0.0000 | 0.8867 |
| 321_4 | baseline | 5m_vs_6m | 0.0000 | 0.0000 |
| 321_5 | all features | 5m_vs_6m | 0.0000 | 0.0000 |
| 321_6 | chosen features | 5m_vs_6m | 0.0000 | 0.0000 |
| 321_7 | baseline | 3s_vs_5z | 0.0000 | 0.0000 |
| 321_8 | all features | 3s_vs_5z | 0.0000 | 0.0000 |
| 321_9 | chosen features | 3s_vs_5z | 0.0000 | 0.0000 |

Last-10-evaluation-point means, 32 episodes per point, 200 points per run.

### Verdict: diverged

The critic diverged. `critic_loss` on task 321_4, sampled through training:

    4.3 -> 39,031 -> 96,526 -> 270,823 -> 203,763 -> 2,196,866 -> 5,511,021 -> 77,631,759

Final `q_taken_mean` values: -45,574 (321_4), -6,947 (321_5), -5,522 (321_6).
SMAC scales rewards so the maximum achievable cumulative return is about 20.

The 3m runs never stabilised at any point. The win-rate trajectory of the
baseline across the full 10M steps:

    0.21, 0.65, 0.03, 0.49, 0.30, 0.45, 0.45, 0.23, 0.73, 0.15, 0.01, 0.91, 0.33, 0.00

The high `best` values are lucky evaluation points sampled from an oscillating
signal, not learned policies. There is no good checkpoint to recover and no
shorter budget that would have worked.

### Cause

`standardise_returns: False` in `src/config/algs/mappo.yaml` (archived in
`configs/mappo.yaml`). Value normalisation is one of the five implementation
factors MAPPO's own paper identifies as critical, and EPyMARL ships it disabled.

The baseline arms (321_1, 321_4, 321_7) carry no `sm_*` flags at all and
diverged identically, so the mechanism cannot be responsible.

**Budget was not the cause.** `mappo.yaml` sets `t_max: 20050000`, so the
10.05M used here is inside EPyMARL's own intended horizon.

### Fix

`standardise_returns=True`, applied identically to every arm. Re-validate the
baseline against the MAPPO paper (100.0 on 3m, 89.1 on 5m_vs_6m, 100.0 on
3s_vs_5z) before running any mechanism comparison.

---

## Set B: QMIX locally

6 runs, 3 maps x 2 mechanism arms, seed 1, dense reward. **No baseline arm was
run**, so these are not self-contained comparisons. Budgets: 4.05M on 3m
(EPyMARL trains off-policy methods for 4M), 10.05M on the two hard maps.
`use_cuda=False`, 6 runs concurrent, ~17.5 h wall clock.

### Result

| Map | Budget | All features | Chosen features | Published QMIX |
|---|---|---|---|---|
| 3m | 4.05M | 0.9988 | 1.0000 | 97.9 +/- 3.6 (CMAE) |
| 5m_vs_6m | 10.05M | 0.2719 | 0.0387 (peak 0.2437) | 70 (SMAC Table 2) |
| 3s_vs_5z | 10.05M | 0.9438 | 0.7169 | 87 (SMAC Table 2) |

3s_vs_5z exceeds the SMAC paper's QMIX figure; 5m_vs_6m falls far short of it.
The 5m_vs_6m chosen-features run collapsed late, ending at 0.0387 after peaking
at 0.2437, so its final figure describes an instability rather than a
performance level.

### Verdict: mechanism inert, and the agent network is wrong

**Fault 1: `use_rnn: False` in `src/config/algs/qmix.yaml`** (archived in
`configs/qmix.yaml`). QMIX and VDN are the only algorithms configured this way;
`mappo`, `iql`, `ia2c` and `coma` all set `use_rnn: True`. SMAC is a Dec-POMDP
and the published QMIX uses a GRU agent network. These runs used a memoryless
feedforward policy. The SMAC paper describes 5m_vs_6m as requiring "precise
focus-fire" and 3s_vs_5z as requiring kiting, both temporal behaviours.

**Fault 2: the exploration bonus is numerically negligible.** Measured from the
archived logs:

| Run | obs-buckets | records | avg N per cell | raw bonus | after anneal | q_taken_mean | bonus as % of Q |
|---|---|---|---|---|---|---|---|
| 5m_vs_6m all feat | 2,003 | 42.1M | ~350 | 0.0053 | 3.7e-5 | 0.873 | 0.004% |
| 3s_vs_5z all feat | 13,433 | 24.5M | ~30 | 0.018 | 9.8e-5 | 8.054 | 0.001% |

Even ignoring the linear anneal, the raw bonus is 0.6% and 0.2% of the Q-scale.

**The schedules are anti-aligned.** The bonus is largest at t=0, when `epsilon`
is still ~1.0 and actions are uniformly random, so it changes nothing. By the
time `epsilon` reaches its 0.05 floor at 50,000 steps (0.5% of a 10M run), counts
have grown enough that the bonus is ~2% of Q and falling.

**The thesis's own diagnostic confirms no effect.** `sm_redundancy_ratio` came
out at 0.7673 (all features) against 0.7714 (chosen features). Identical. The
metric built to measure "reduced redundant state-action sampling" shows no
reduction and no difference between arms.

### Consequence for the feature-selection hypothesis

The all-features versus chosen-features gap (+0.227 on 3s_vs_5z, +0.233 on
5m_vs_6m) is **not** evidence against restricted-space counting. A perturbation
of 0.004% of the Q-scale cannot produce a 0.23 win-rate difference. The
hypothesis was not tested. The most likely explanation of the gap is
single-seed variance plus the late collapse of the 5m_vs_6m chosen-features run.

### `beta` is not scale-invariant

`q_taken_mean` is 0.87 on 5m_vs_6m and 8.05 on 3s_vs_5z, a 9x difference. A
fixed `beta=0.1` therefore means a 9x different relative perturbation per map,
so cross-map comparison is incoherent as currently parameterised.

### Note on the linear anneal added 2026-11-17

It may have corrected a misdiagnosis. The reasoning was that new obs-buckets
keep appearing, so N stays small and the bonus never decays. But that
observation concerned the *number of buckets*, not N *per bucket-action cell*,
which reaches the hundreds. The 1/sqrt(N+1) term was already decaying hard on
its own, and the anneal multiplies an already-negligible bonus by a further
~0.007.

---

## What to do next

1. **Phase 0, both algorithms: validate the baseline before measuring
   anything.** QMIX with `use_rnn=True`, MAPPO with `standardise_returns=True`,
   matched budgets, one seed. The acceptance test is reproducing the published
   figures above. No mechanism result is interpretable until this passes.
2. **Phase 1: make the mechanism capable of acting.** Scale the bonus relative
   to the spread of Q over actions instead of using an absolute `beta`; drop or
   shorten the linear anneal; extend `epsilon_anneal_time` so exploration
   pressure exists beyond 0.5% of training, applied identically to every arm.
   Add a diagnostic logging `bonus / Q-spread` so inertness shows up in minutes
   rather than after 17 hours.
3. **Phase 2, only if Phase 1 gives a live mechanism:** decouple the exploration
   policy from the target policy (CMAE ablation: 47.7% -> 25.4% without it),
   then temporal commitment (MAVEN).
4. **Phase 3:** five seeds on whichever configuration shows an effect.

---

## Contents of this folder

    SUMMARY.md                      this file
    configs/qmix.yaml               QMIX config as run (note use_rnn: False)
    configs/mappo.yaml              MAPPO config as run (note standardise_returns: False)
    configs/sc2.yaml                environment config as run
    qmix_local/run_qmix_local.sh    the script that launched set B
    qmix_local/logs/*.log           full stdout/stderr of all 6 QMIX runs
    qmix_local/curves/*.csv         t_env vs test_battle_won_mean, for plotting
    mappo_cluster/mappo_321_summary.txt   job states, config and results for array 321
    mappo_cluster/mappo_runs.txt    the 9 cluster run configurations

The full MAPPO `.err` logs remain on krull at
`/projects/users/jronald/marl-cluster/logs/mappo-marl-321_*.err` and were not
copied here; only the extracted summary was.

All figures in this record are single-seed. CMAE's own comparator on this
benchmark reports a spread of +/- 16.9, wider than its mean, so no single-seed
difference should be treated as a result.

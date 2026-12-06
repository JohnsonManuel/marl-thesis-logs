# QMIX + shared exploration memory: nine-run comparison, 2026-11-24

All 9 runs completed, no crashes. **Single seed (1), dense reward.**
See `report.pdf` for the same content laid out with figures.

## Result

Last-10-evaluation-point means; 32 test episodes per point.

| Scenario | Budget | Baseline | All features | Chosen features | Published QMIX |
|---|---|---|---|---|---|
| `3m` | 4.05M | 0.9944 | 0.9919 | **0.9981** | 97.9 +/- 3.6 (CMAE, dense) |
| `3s_vs_5z` | 10.05M | 0.9450 | 0.9200 | **0.9925** | 87 (SMAC Table 2) |
| `5m_vs_6m` | 10.05M | 0.7513 | 0.8144 | **0.8544** | 70 (SMAC Table 2) |

Difference from baseline:

| Scenario | All features | Chosen features |
|---|---|---|
| `3m` | -0.0025 | +0.0037 |
| `3s_vs_5z` | -0.0250 | +0.0475 |
| `5m_vs_6m` | +0.0631 | **+0.1031** |

**Chosen features is the best arm on all three scenarios**, and the margin grows
with difficulty. Every arm including the baselines now exceeds the published
QMIX figures for these maps.

## Why this set is interpretable and the 2026-11-19 set was not

Two configuration faults were fixed first, neither in the mechanism's design.

**`use_rnn: False` in EPyMARL's `qmix.yaml`.** QMIX and VDN are the only
algorithms configured that way; `mappo`, `iql`, `ia2c` and `coma` all use
`True`. SMAC is a Dec-POMDP and the published QMIX uses a GRU agent network.
Fixed with `use_rnn=True` on every arm: `5m_vs_6m` moved from 0.159 to about
0.75 at the same step count, a 4.7x change from one flag.

**The bonus was numerically inert.** With an absolute `beta` it decayed to about
0.004% of the Q-scale once counts reached the hundreds, and `q_taken_mean`
ranged from 0.87 to 8.05 across maps, so one `beta` meant a 9x different
perturbation per scenario. Fixed with `sm_bonus_scaling=relative`, which
measures the bonus against the spread of whatever the action selector adds it
to and rescales novelty across the available actions. Mid-run the bonus reached
about 9% of that spread.

**Consequence for the earlier reading.** The 19 November set appeared to show
all-features beating chosen-features by 0.23. That cannot have been a mechanism
effect: a perturbation of 0.004% of the Q-scale cannot move a win rate by 0.23.
With a functioning mechanism the ordering reverses on every map.

## Configuration

Nine runs, three scenarios x three arms. Within a scenario the arms are
identical except for the mechanism flags. Baselines receive no `sm_*` flags.

| # | Arm | Scenario | Steps | Eval every | Hashed features |
|---|---|---|---|---|---|
| 1 | baseline | `3m` | 4,050,000 | 20,000 | mechanism off |
| 2 | all features | `3m` | 4,050,000 | 20,000 | whole observation (30) |
| 3 | chosen features | `3m` | 4,050,000 | 20,000 | enemy block `4:19` (15) |
| 4 | baseline | `5m_vs_6m` | 10,050,000 | 50,000 | mechanism off |
| 5 | all features | `5m_vs_6m` | 10,050,000 | 50,000 | whole observation (55) |
| 6 | chosen features | `5m_vs_6m` | 10,050,000 | 50,000 | enemy block `4:34` (30) |
| 7 | baseline | `3s_vs_5z` | 10,050,000 | 50,000 | mechanism off |
| 8 | all features | `3s_vs_5z` | 10,050,000 | 50,000 | whole observation (48) |
| 9 | chosen features | `3s_vs_5z` | 10,050,000 | 50,000 | enemy block `4:34` (30) |

All arms: `use_rnn=True`, `use_cuda=False`, `test_nepisode=32`, `seed=1`,
`epsilon_anneal_time=50000` (EPyMARL default, left alone so the baseline stays
the published configuration), dense reward.

Mechanism arms additionally: `sm_active_selection=True`,
`sm_count_mode=per_agent`, `sm_combine=minimum`, `sm_select_beta=0.1`,
`sm_hash_dim=16`, `sm_bonus_scaling=relative`, `sm_beta_anneal_time` = the full
budget (linear decay to zero, after CMAE Alg. 1), and `sm_obs_slice` per the
table above.

## Observation layout, read from the live environment

| Scenario | Obs dim | Enemies | Features per enemy | Enemy block |
|---|---|---|---|---|
| `3m` | 30 | 3 | 5 | `4:19` |
| `5m_vs_6m` | 55 | 6 | 5 | `4:34` |
| `3s_vs_5z` | 48 | 5 | 6 | `4:34` |

The enemy block spans the same indices on the two hard maps for different
reasons: six enemies x five features against five enemies x six, because Protoss
units carry a shield value. Deriving this by hand as 5x5 would have given `4:29`
and silently hashed part of the ally block.

## Final diagnostics

| Run | bonus_max | decision spread | redundancy_ratio | q_taken_mean |
|---|---|---|---|---|
| `3m` all feat | 0.0016 | 0.8549 | 0.7207 | 1.3534 |
| `3m` chosen feat | 0.0017 | 0.9108 | 0.7795 | 1.3916 |
| `5m_vs_6m` all feat | 0.0014 | 2.1385 | 0.7553 | 1.0552 |
| `5m_vs_6m` chosen feat | 0.0015 | 2.1804 | 0.7693 | 1.0305 |
| `3s_vs_5z` all feat | 0.0001 | 0.2304 | 0.7444 | 7.3441 |
| `3s_vs_5z` chosen feat | 0.0001 | 0.2124 | 0.7897 | 7.4152 |

**The small end-of-run bonus is the anneal, not the old bug.** It is read at the
end of training, where `sm_beta_anneal_time` has driven influence to zero by
design. Mid-run it reached about 9% of the decision spread. In the 19 November
runs it was 0.004% throughout.

**`sm_redundancy_ratio` is not comparable across these arms.** Chosen-features
reads higher than all-features on every map (0.7795 vs 0.7207, 0.7693 vs
0.7553, 0.7897 vs 0.7444). A coarser projection produces fewer buckets, so a
greater share are necessarily shared; the metric reflects the size of the hash
space as much as the behaviour. It is only valid between arms hashing the same
space, and does not support a claim about reduced redundant sampling here.

## Cost

Nine runs concurrently on one 16-core machine, CPU only, 27 GB RAM. Peak usage
23 GB, swap never touched. About 27 h total elapsed.

| Run | Wall time |
|---|---|
| `3m` baseline / all / chosen | 9:47:35 / 10:52:03 / 10:52:12 |
| `3s_vs_5z` baseline / all / chosen | 1d 0:21:59 / 1d 1:29:22 / 1d 1:59:39 |
| `5m_vs_6m` baseline / all / chosen | 1d 0:46:20 / 1d 3:22:58 / 1d 3:13:24 |

## What this establishes

**Supported.** `use_rnn=True` is necessary: a 4.7x change on `5m_vs_6m` at
matched steps is far too large to be seed noise. The mechanism is no longer
inert and measurably influences action selection. The baseline reproduces and
exceeds published QMIX, so the comparison happens in a valid regime.

**Suggested, not established.** Chosen features beats the baseline on all three
maps, and restricted-space counting beats hashing everything. The consistent
ordering across three scenarios is encouraging, but every figure is one seed.
CMAE reports a spread of +/- 16.9 for its comparator on this benchmark, wider
than its own mean, and `5m_vs_6m` chosen-features moved between 0.8775 and
0.8544 during the final three hours.

**Not addressed.** No measurement supports the "reduces redundant state-action
sampling" claim, since the diagnostic built for it is not comparable across
projections. The exploration policy is still not decoupled from the target
policy (CMAE ablation: 47.7% -> 25.4% without it). There is still no temporal
commitment (MAVEN's central criticism).

## Next run

Five seeds on `5m_vs_6m` and `3s_vs_5z`: two scenarios x three arms x five
seeds, reusing seed 1. That is what converts the ordering above into a
defensible result.

## A caution recorded for later

The `3s_vs_5z` all-features arm sat at exactly 0.0000 until about 7M steps, then
climbed 0.0644 -> 0.4369 -> 0.6588 -> 0.9200. A mid-run snapshot would have
supported the conclusion that hashing the full observation prevents learning on
that scenario. The completed run shows a severe sample-efficiency penalty with a
near-full recovery instead. Do not read partial runs as results.

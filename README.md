# Run logs and metrics for the master's thesis

Multi-Agent Reinforcement Learning (MARL) using Collaborative Exploration
Communication — Johnson Manuel Ronald Joseph Muller, BTU Cottbus-Senftenberg.

This repository is the raw evidence behind every number in the thesis. It is an
archive, not a codebase: nothing here is meant to be run. The two repositories
it belongs with are

- **the mechanism** — <https://github.com/JohnsonManuel/epymarl> (branch
  `shared-exploration-memory`), the code that produced these logs;
- **the experiments** —
  <https://github.com/JohnsonManuel/marl-shared-exploration-experiments>, the
  scripts and configurations that launched them.

769 files, 323 MB. Directory names match the experiment numbering used in the
thesis.

## What is here

| Directory | Thesis | Runs | What it is |
|---|---|---|---|
| `experiment_1_qmix_local_2026-11-24/` | Experiment 1 | 9 | QMIX on the workstation, 3 scenarios × 3 configurations, seed 1. The first set in which both baseline and mechanism were correctly configured. Includes curves, configs and a report. |
| `experiment_2_qmix_cluster_2026-12-03/` | Experiment 2 | 45 | **The thesis's published results.** Cluster jobs 378 and 379, 3 scenarios × 3 configurations × 5 seeds, all exit 0, zero tracebacks. |
| `experiment_3_mappo_cluster/` | Experiment 3 | 3 × 9 | MAPPO arrays 321, 337 and 365, nine tasks each. All three campaigns diverged; the thesis reports them as documented framework defects rather than results. How much of each array is archived here varies — see the caveat below. |
| `experiment_4_iql_local/` | Experiment 4 | 12 | IQL on the workstation, in two campaigns: a stability check (2026-11-26) and the single-seed comparison reported in the thesis (2026-12-03). |
| `experiment_5_redundancy_cloud_2026-12-06/` | Experiment 5 | 6 | Instrumented baselines on a rented cloud VM, measuring the redundancy of a team that explores independently. **Incomplete — see the caveat below.** |
| `reproducibility_hetzner_qmix_2026-12-04/` | — | 9 | Experiment 2's configuration repeated on different hardware at seed 1, as a cross-machine reproducibility check. |
| `cluster_sacred_store/` | — | 114 | The experiment tracker's own records for every cluster run, 2026-11-17 to 2026-12-03: 77 QMIX and 37 MAPPO. This is the authoritative structured record. |
| `superseded/` | — | 7 + 7 + 30 | Three earlier campaigns kept for the record. **Not comparable to anything above** — see the caveat below. |
| `analysis_scripts/` | — | — | The scripts that turned these logs into the thesis's tables. |

## Reading a run

Every run appears in two forms. The `.log` files are the training process's
stdout, one block per evaluation point. The tracker's `metrics.json` is the same
information as parallel arrays:

```python
import json
m = json.load(open("cluster_sacred_store/qmix/5m_vs_6m/18/metrics.json"))
steps  = m["test_battle_won_mean"]["steps"]
values = m["test_battle_won_mean"]["values"]
```

`test_battle_won_mean` is the metric the thesis reports. A run's headline figure
is the mean of its **last ten evaluation points**, which on the hard scenarios is
320 evaluation episodes; a scenario's figure is the mean over its five seeds.
Single evaluation points are noisy enough to mislead, and three readings during
this project were retracted for being taken from one.

`sm_redundancy_ratio` is the redundancy measure defined in the thesis.
`sm_decision_spread` and `sm_bonus_max` record whether the mechanism was
numerically capable of changing a decision.

Three settings separate a valid run from a wasted one, and all three are
recorded in each run's `config.json`:

| Setting | Required | Why |
|---|---|---|
| `use_rnn` | `True` | The framework ships `False` for QMIX. With a memoryless policy, `5m_vs_6m` scores 0.159 instead of 0.75. |
| `standardise_rewards` | `False` | The framework ships `True`. SMAC rewards are non-negative, so subtracting a running mean turns ordinary timesteps into penalties; with it on, `3s_vs_5z` never learns at all. |
| `sm_bonus_scaling` | `relative` | With `absolute` the bonus decays to 0.004 % of the value scale and the mechanism is inert, making every comparison meaningless. |

Experiment 2's 45 runs all carry `standardise_rewards: False` and
`use_rnn: True`; this was verified from the logs of every run rather than from
the submit script.

## Caveats

**Experiment 5 is incomplete.** Its `3m` runs reached the full 4.05M-step
budget. Its four hard-scenario runs reached between 55 and 62 % of a 10.05M-step
budget before the thesis was submitted, and the measure is still rising at that
point. The thesis says so where it reports them. Its baseline is also one seed
against the mechanism's five.

The directory also holds eight `_s2` and `_s3` logs that stop between 50k and
60k steps. **These are not seeds.** They are an earlier launch that was stopped
deliberately a few minutes in, before the campaign was reduced to one seed.
Experiment 5 is the six `_s1` runs only.

**The `superseded/` sets must not be pooled with the others.** Each ran a
different configuration, and in two cases a faulty one:

- `2026-11-17_qmix_local/` — early local QMIX, before the `use_rnn` fix.
- `2026-11-19_runs/` — both algorithms, both invalidated by configuration
  faults outside the mechanism (`use_rnn: False` for QMIX,
  `standardise_returns: False` for MAPPO). The mechanism was also numerically
  inert, so the apparent 0.23 difference between its two configurations cannot
  have been caused by the mechanism.
- `2026-12-02_qmix_job376/` — 30 runs with `standardise_rewards: True`. Its
  `5m_vs_6m` arm appeared to show a +0.116 improvement at p ≈ 0.09. Under the
  corrected configuration that gain disappears, so **it must not be cited as
  supporting evidence.**

**MAPPO array 321's stdout was never pulled** from the cluster; only a summary
is archived under `experiment_3_mappo_cluster/array_321_2026-11-19/`. Its
metrics survive in full in `cluster_sacred_store/mappo/` among the runs dated
2026-11-19. The same holds for array 365, dated 2026-11-26.

**One extra run.** `cluster_sacred_store/qmix/3s_vs_5z/16/` carries Experiment
2's configuration but stops at 550k steps. It is job 377, the diagnostic that
established the `standardise_rewards` setting, not a sixth seed. Experiment 2 is
exactly 45 runs.

## What is deliberately not archived

Three categories were excluded, and `.gitignore` keeps them out:

- **Model checkpoints** (`*.th`, about 110 MB) — binary weights, of no evidential
  value once the metrics are here.
- **Replay videos** (`*.mp4`, about 162 MB) — rendered from those checkpoints by
  `make_videos.sh` in the Experiment 2 directory. Two limits are worth
  recording: the mechanism is inactive during evaluation, so a video shows what
  a configuration *learned* and never how it explored; and the 8-episode figures
  those renders report are biased +0.057 high against the five-seed means, 6 of 8 renders higher. The
  renders themselves are published at github.com/JohnsonManuel/marl-thesis-videos.
- **The tracker's `info.json`** (about 79 MB) — a byte-for-byte duplicate of the
  metrics in `metrics.json`.

Both excluded categories still exist on the author's workstation under
`~/Master_Thesis_John/experiments/`.

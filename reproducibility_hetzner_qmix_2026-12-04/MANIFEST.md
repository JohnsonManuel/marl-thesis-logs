# Hetzner cloud backup — QMIX, seed 1, 9 runs

Rented CCX43 (16 vCPU, 61 GB, Ubuntu 24.04) at <cloud-vm-ip>, run 2026-12-03 00:27
to 2026-12-04 00:35 UTC (1 d 1 h 4 m). **Server deleted after collection.**
Launched by `cloud/run_qmix_backup.sh single` at marl-cluster commit `63e3246`.

**NOT a thesis result — seed 1 only.** Jobs 378/379 remain the published set
(`../2026-12-03_qmix_published/`). This existed because the cluster was a single
point of failure, and it doubles as a cross-machine reproducibility check.

All 9 COMPLETED, zero tracebacks, full budget. Configuration verified from the
logs: `standardise_rewards: False` 9/9, `use_rnn: True` + `agent: 'rnn'` 9/9,
`test_nepisode: 32`, `use_cuda: False` — identical to job 378.

## Results (last-10 evaluation points)

| Map | baseline | all features | chosen features |
|---|---|---|---|
| `3m` | 0.9788 | 0.9681 | 0.9781 |
| `5m_vs_6m` | 0.7400 | **0.8175** | 0.6719 |
| `3s_vs_5z` | 0.9806 | 0.9907 | **0.9944** |

## Cross-machine reproducibility, seed 1 vs job 378's seed 1

| Map | Arm | Cluster | Hetzner | Delta |
|---|---|---|---|---|
| `3m` | baseline | 0.9744 | 0.9788 | +0.004 |
| | all features | 0.9881 | 0.9681 | -0.020 |
| | chosen features | 0.9675 | 0.9781 | +0.011 |
| `3s_vs_5z` | baseline | 0.9919 | 0.9806 | -0.011 |
| | all features | 0.9688 | 0.9907 | +0.022 |
| | chosen features | 0.9875 | 0.9944 | +0.007 |
| `5m_vs_6m` | baseline | 0.6606 | 0.7400 | **+0.079** |
| | all features | 0.7775 | 0.8175 | +0.040 |
| | chosen features | 0.7812 | 0.6719 | **-0.109** |

**`3m` and `3s_vs_5z` agree within +/-0.022 across machines. `5m_vs_6m` does not**
(+0.079 / -0.109 on the same seed and configuration). Not a contradiction: the
cluster's own five baseline seeds on that map span 0.661-0.844, so a +/-0.1 gap sits
inside the map's seed spread. SMAC's seed does not fully determine SC2 engine
behaviour across machines, so same-seed runs are not bit-identical. State this
honestly rather than presenting the reproducibility check as uniformly tight.

## What is here — 56 MB, complete

| Path | Contents |
|---|---|
| `*_s1.log` (9) | stdout per run, every evaluation point |
| `sacred/` | 59 files — Sacred `metrics.json` / `config.json` / `info.json` / `cout.txt` |
| `models/` | 135 `.th` files — checkpoints for all 9 runs |
| `backup_single_driver.log` | the launcher's own output (arms, order, start time) |
| `setup.log` | 6 MB — the full cloud provisioning transcript |
| `requirements-cloud.txt` | **the exact pip set installed on the VM** |

`requirements-cloud.txt` was **untracked** in the marl-cluster repo, so it existed
only on that server — it is the one artifact here that could not have been
reconstructed. It documents the cloud environment the 9 runs actually ran in.

Verified by count against the server before deletion: sacred 59 = 59,
checkpoints 135 = 135, run logs 9 = 9. Everything else remaining on the VM was pip
cache, or files belonging to the public epymarl/smac checkouts.

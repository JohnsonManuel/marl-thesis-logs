# Jobs 378 + 379 — the thesis's published QMIX results

Pulled from krull (`/projects/users/jronald/marl-cluster`) on 2026-12-03.
45 runs = 3 maps x 3 arms x 5 seeds. All COMPLETED exit 0:0, zero tracebacks.

- job **378** `qmix-pub-hard` — 30 runs, `5m_vs_6m` + `3s_vs_5z`, 10.05M steps, 20:18:30
- job **379** `qmix-pub-3m` — 15 runs, `3m`, 4.05M steps, 05:38:25

## What is here

| Path | Contents |
|---|---|
| `qmix_published_hard_378/*.log` | 30 training logs — **the authoritative source**, every eval point |
| `qmix_published_3m_379/*.log` | 15 training logs |
| `*/worker.sh` | the exact launch script each task ran |
| `sacred/qmix/<map>/<id>/` | `metrics.json`, `info.json`, `config.json`, `cout.txt` per run |
| `qmix_published_hard/`, `qmix_published_3m/` | empty dir skeletons; held only model checkpoints |

**Checkpoints.** `models_hard/` holds **all 30 hard-map runs**, 6 checkpoints each
(steps ~30, 2M, 4M, 6M, 8M, 10M), 180 checkpoints / 92 MB. `models_5m_vs_6m_chosenfeat_s1/`
is an earlier standalone pull of one of those runs — redundant, safe to delete.

**Still on the cluster:** job 379's `3m` checkpoints (15 runs, ~45 MB) under
`results/qmix_published_3m/<run>/models/`. Pull with:

    rsync -avzP --include='*/' --include='*/models/***' --exclude='*' \
      jronald@<cluster-login-host>:/projects/users/jronald/marl-cluster/results/qmix_published_3m/ \
      models_3m/

**Gotchas when loading a checkpoint:**
1. `conda activate marl` first. The `base` env has no `yaml` and the run dies at import.
2. EPyMARL names the run directory with a space and colons
   (`qmix_seed1_5m_vs_6m_2026-12-02 12:07:41.186685`), so `checkpoint_path` must be quoted.
3. Pass the run directory, not the step subdirectory; add `load_step=<N>` to pick one.
4. `use_rnn=True` is mandatory on load or the GRU weights will not fit the agent.
5. The `sm_*` flags are not needed for evaluation — the bonus only affects action
   selection during training.

Working example:

    conda activate marl && cd ~/Projects/epymarl && python src/main.py --config=qmix \
      --env-config=sc2 with env_args.map_name=5m_vs_6m use_rnn=True \
      standardise_rewards=False evaluate=True save_replay=True test_nepisode=8 seed=1 \
      checkpoint_path="<abs path>/models_hard/5m_vs_6m_chosenfeat_s1/models/qmix_seed1_5m_vs_6m_2026-12-02 12:07:41.186685"

Then convert the `.SC2Replay` from `~/StarCraftII/Replays/` with
`~/Projects/epymarl/replay_to_video.py`. Do not use `pysc2.bin.play` — see CLAUDE.md.

## Sacred run IDs — MAP-SPECIFIC, ranges overlap between maps

| Map | baseline | all features | chosen features |
|---|---|---|---|
| `3m` | 1, 3, 7, 10, 13 | 2, 5, 9, 12, 15 | 4, 6, 8, 11, 14 |
| `5m_vs_6m` | 16, 19, 22, 25, 28 | 17, 20, 23, 26, 29 | 18, 21, 24, 27, 30 |
| `3s_vs_5z` | 18, 21, 24, 27, 30 | 19, 22, 25, 28, 31 | 20, 23, 26, 29, 32 |

**DO NOT USE** these, which share the same `sacred/qmix/` tree:
- `5m_vs_6m` and `3s_vs_5z` ids **1-15** — job **376**, `standardise_rewards=True`, void
  (all 15 `3s_vs_5z` runs scored exactly 0.0000)
- `3s_vs_5z` ids **16-17** — job **377**, the 600k `standardise_rewards` validation pair
- everything under `sacred/mappo/` — the three lost MAPPO campaigns, not published

Distinguish them by config: the published runs are the only QMIX runs with
`standardise_rewards: false` AND `t_max` at full budget.

## Configuration, verified twice

Once from each run's own stdout log, once from each run's Sacred `config.json`:
`standardise_rewards: False`, `use_rnn: True` / `agent: 'rnn'`, `test_nepisode: 32`,
`use_cuda: False`, `standardise_returns: False`, `batch_size_run: 1`.
Baselines carry `sm_active_selection: False`; mechanism arms `True` with
`sm_bonus_scaling: relative`, `sm_count_mode: per_agent`, `sm_combine: minimum`,
`sm_select_beta: 0.1`, `sm_hash_dim: 16`, and `sm_obs_slice` `all` vs `4:19` (`3m`) /
`4:34` (hard maps).

All 45 reached full budget with identical eval-point counts: 80 on `3m`, 200 on the
hard maps.

## Results

See the "FINAL RESULTS" section of `../../CLAUDE.md`. Headline: **no win-rate effect
on any map** (all |delta| <= 0.031, p >= 0.295), baselines exceeding published QMIX
everywhere, and a seed-variance reduction on two of three maps that reverses on
`3s_vs_5z`.

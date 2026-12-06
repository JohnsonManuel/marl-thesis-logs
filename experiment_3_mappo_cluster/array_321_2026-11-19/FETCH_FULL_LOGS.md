# Fetching the full cluster logs

Only the summary is archived here. The full per-task logs (about 200 evaluation points each, plus
critic traces and StarCraft II engine output) stay on krull under
`/projects/users/jronald/marl-cluster/logs/`.

To pull them, run from a LOCAL terminal, not from inside an ssh session:

```bash
scp 'jronald@krull:/projects/users/jronald/marl-cluster/logs/mappo-marl-321_*' \
    ~/Master_Thesis_John/experiment_logs/mappo_cluster_321_2026-11-19/logs/
```

Model checkpoints, saved every 1M steps, are under
`/projects/users/jronald/marl-cluster/results/<map>_<arm>_s1/`. They are of limited value for this
array because the critic diverged, so no checkpoint holds a good policy.

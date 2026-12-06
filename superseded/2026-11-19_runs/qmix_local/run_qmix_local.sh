#!/bin/bash
# ==============================================================================
# QMIX local sweep: the shared exploration memory on all three scenarios.
#
# Six runs, no baseline arm (requested). Two mechanism settings per scenario:
#   allfeat     hash the whole observation
#   chosenfeat  hash only the enemy block (verified indices per scenario)
#
# Budgets are per scenario rather than uniform. EPyMARL trains off-policy
# methods for 4M against 40M for on-policy, and the published QMIX figures on
# 3m sit at 2M, so 4.05M is already twice the convergence point there. The two
# hard scenarios get 10.05M, matching the budget MAVEN uses on SMAC.
#
# use_cuda=False: measured 213 steps/s on CPU against 161 on GPU for 3m. The
# networks are 64-unit GRUs, too small to amortise the kernel launches, and
# every step must return to the CPU for the game engine regardless. Keeping the
# GPU out of it means concurrency is bounded by cores, not by one saturated
# device.
#
# test_interval is scaled per budget so every run produces about 200 evaluation
# points, keeping evaluation overhead proportionate. test_nepisode=32 follows
# the SMAC benchmark protocol.
# ==============================================================================
set -u

export SC2PATH=/home/masterjet/StarCraftII
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PY=/home/masterjet/miniconda3/envs/marl/bin/python
EP=/home/masterjet/Projects/epymarl
LOGS=$EP/train_logs/qmix_local

cd "$EP" || exit 1

# arm | map | obs_slice | steps | test_interval
RUNS=(
  "allfeat     3m        all    4050000   20000"
  "chosenfeat  3m        4:19   4050000   20000"
  "allfeat     5m_vs_6m  all   10050000   50000"
  "chosenfeat  5m_vs_6m  4:34  10050000   50000"
  "allfeat     3s_vs_5z  all   10050000   50000"
  "chosenfeat  3s_vs_5z  4:34  10050000   50000"
)

for r in "${RUNS[@]}"; do
    # shellcheck disable=SC2086
    set -- $r
    arm=$1; map=$2; slice=$3; steps=$4; tint=$5
    tag="${map}_${arm}_s1"
    echo "[launch] $tag  steps=$steps slice=$slice"
    nohup "$PY" src/main.py --config=qmix --env-config=sc2 \
        with "env_args.map_name=${map}" \
             "t_max=${steps}" \
             test_nepisode=32 \
             "test_interval=${tint}" \
             use_cuda=False \
             save_model=True \
             save_model_interval=1000000 \
             "local_results_path=${EP}/results/qmix_local/${tag}" \
             seed=1 \
             sm_active_selection=True \
             sm_count_mode=per_agent \
             sm_combine=minimum \
             "sm_obs_slice=${slice}" \
             sm_select_beta=0.1 \
             sm_hash_dim=16 \
             "sm_beta_anneal_time=${steps}" \
        > "$LOGS/${tag}.log" 2>&1 &
    sleep 15   # stagger SC2 launches so they do not race for ports
done

wait
echo "[done] all QMIX local runs finished"

#!/bin/bash
# ==============================================================================
# QMIX local sweep, corrected. 9 runs: 3 scenarios x 3 arms.
#
#   baseline     no sm_* flags at all -- unmodified QMIX
#   allfeat      hash the whole observation
#   chosenfeat   hash only the enemy block (verified indices per scenario)
#
# Two corrections after the 2026-11-19 runs, which were not interpretable:
#
#   use_rnn=True              EPyMARL's qmix.yaml sets use_rnn: False, while
#                             mappo, iql, ia2c and coma all set True. SMAC is a
#                             Dec-POMDP and the published QMIX uses a GRU agent;
#                             ours was a memoryless feedforward policy. That is
#                             the clearest candidate for 5m_vs_6m reaching 0.272
#                             against a published 70. Applied to EVERY arm.
#
#   sm_bonus_scaling=relative Mechanism arms only. The absolute bonus decayed to
#                             ~0.004% of the Q-scale, so the mechanism was inert
#                             and sm_redundancy_ratio was identical across arms.
#                             Measured after the change: ~5% of the Q-spread,
#                             growing with it rather than vanishing.
#
# Everything else is held fixed across arms: algorithm, network, schedule,
# budget, seed, evaluation protocol. epsilon_anneal_time is left at EPyMARL's
# default so the baseline remains the published configuration and can be checked
# against SMAC Table 2 (QMIX: 70 on 5m_vs_6m, 87 on 3s_vs_5z).
#
# use_cuda=False: 213 steps/s on CPU against 161 on GPU, and it frees the GPU so
# concurrency is bounded by the 16 cores.
# ==============================================================================
set -u

export SC2PATH=/home/masterjet/StarCraftII
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PY=/home/masterjet/miniconda3/envs/marl/bin/python
EP=/home/masterjet/Projects/epymarl
LOGS=$EP/train_logs/qmix_fixed
MAXPAR=9

mkdir -p "$LOGS"
cd "$EP" || exit 1

# arm | map | obs_slice | steps | test_interval
RUNS=(
  "baseline    3m        -      4050000   20000"
  "allfeat     3m        all    4050000   20000"
  "chosenfeat  3m        4:19   4050000   20000"
  "baseline    5m_vs_6m  -     10050000   50000"
  "allfeat     5m_vs_6m  all   10050000   50000"
  "chosenfeat  5m_vs_6m  4:34  10050000   50000"
  "baseline    3s_vs_5z  -     10050000   50000"
  "allfeat     3s_vs_5z  all   10050000   50000"
  "chosenfeat  3s_vs_5z  4:34  10050000   50000"
)

for r in "${RUNS[@]}"; do
    # shellcheck disable=SC2086
    set -- $r
    arm=$1; map=$2; slice=$3; steps=$4; tint=$5
    tag="${map}_${arm}_s1"

    mech=()
    if [ "$arm" != "baseline" ]; then
        mech=(sm_active_selection=True sm_count_mode=per_agent sm_combine=minimum
              "sm_obs_slice=${slice}" sm_select_beta=0.1 sm_hash_dim=16
              "sm_beta_anneal_time=${steps}" sm_bonus_scaling=relative)
    fi

    if [ -n "${DRY_RUN:-}" ]; then
        echo "[dry-run] $tag"
        echo "    $PY src/main.py --config=qmix --env-config=sc2 with" \
             "env_args.map_name=${map} t_max=${steps} test_nepisode=32" \
             "test_interval=${tint} use_cuda=False use_rnn=True save_model=True" \
             "save_model_interval=1000000 local_results_path=${EP}/results/qmix_fixed/${tag}" \
             "seed=1 ${mech[*]}"
        continue
    fi

    while [ "$(jobs -rp | wc -l)" -ge "$MAXPAR" ]; do sleep 30; done
    echo "[launch] $tag steps=$steps slice=$slice"
    nohup "$PY" src/main.py --config=qmix --env-config=sc2 \
        with "env_args.map_name=${map}" \
             "t_max=${steps}" \
             test_nepisode=32 \
             "test_interval=${tint}" \
             use_cuda=False \
             use_rnn=True \
             save_model=True \
             save_model_interval=1000000 \
             "local_results_path=${EP}/results/qmix_fixed/${tag}" \
             seed=1 \
             "${mech[@]}" > "$LOGS/${tag}.log" 2>&1 &
    sleep 15
done

wait
echo "[done] all QMIX runs finished"

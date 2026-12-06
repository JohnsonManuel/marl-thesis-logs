#!/bin/bash
set -uo pipefail
project="/projects/users/${USER}/marl-cluster"
image="/datasets/containers/ml-workspace.sif"
epymarl="${project}/epymarl"
venv="${project}/.venv-cluster"
config="${project}/configs/qmix_published_hard.txt"
logs="$1"
per_node="$2"

export SC2PATH="${project}/StarCraftII"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

offset=$(( SLURM_PROCID * per_node ))
echo "[worker] node=$(hostname) procid=${SLURM_PROCID} handling runs $((offset+1))..$((offset+per_node))"

cd "${epymarl}" || exit 1

for i in $(seq 1 "${per_node}"); do
    idx=$(( offset + i ))
    line="$(grep -vE '^\s*(#|$)' "${config}" | sed -n "${idx}p")"
    [ -z "${line}" ] && continue
    read -r ARM MAP OBS_SLICE STEPS SEED TEST_INTERVAL <<< "${line}"
    tag="${MAP}_${ARM}_s${SEED}"

    MECH=()
    if [ "${ARM}" != "baseline" ]; then
        MECH=(sm_active_selection=True sm_count_mode=per_agent sm_combine=minimum
              "sm_obs_slice=${OBS_SLICE}" sm_select_beta=0.1 sm_hash_dim=16
              "sm_beta_anneal_time=${STEPS}" sm_bonus_scaling=relative)
    fi

    echo "[worker] launching ${tag}"
    apptainer exec \
        --env SC2PATH="${SC2PATH}" \
        --env OMP_NUM_THREADS=1 \
        --env MKL_NUM_THREADS=1 \
        --bind /projects:/projects,/datasets:/datasets,/scratch:/scratch \
        "${image}" \
        "${venv}/bin/python" "${epymarl}/src/main.py" \
            --config=qmix --env-config=sc2 \
            with "env_args.map_name=${MAP}" \
                 "t_max=${STEPS}" \
                 test_nepisode=32 \
                 "test_interval=${TEST_INTERVAL}" \
                 use_cuda=False \
                 use_rnn=True \
                 standardise_rewards=False \
                 save_model=True \
                 save_model_interval=2000000 \
                 "local_results_path=${project}/results/qmix_published_hard/${tag}" \
                 "seed=${SEED}" \
                 "${MECH[@]}" > "${logs}/${tag}.log" 2>&1 &
    sleep 10   # stagger SC2 launches so they do not race for ports
done

wait
echo "[worker] node=$(hostname) finished its ${per_node} runs"

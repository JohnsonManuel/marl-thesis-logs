#!/usr/bin/env bash
# Render SC2 videos from job 378 checkpoints.
#
#   bash make_videos.sh outlier     # finding 1: the 3s_vs_5z seed-4 outlier
#   bash make_videos.sh variance    # finding 2: the 5m_vs_6m baseline spread
#   bash make_videos.sh all
#   bash make_videos.sh <target> --dry-run      # print the plan, launch nothing
#
# Each target renders one mp4 per run into ./videos/ and appends a row to
# videos/SUMMARY.tsv recording the win rate the evaluation actually measured,
# so a video is never separated from its number.
#
# Refuses to start while training is running -- every render launches an SC2
# instance and would contend with it. Override with --force only if you know
# the machine is idle.

set -euo pipefail

ARCHIVE="/home/masterjet/Master_Thesis_John/experiments/2026-12-03_qmix_published"
EPYMARL="/home/masterjet/Projects/epymarl"
PY="/home/masterjet/miniconda3/envs/marl/bin/python"
REPLAY_DIR="/home/masterjet/StarCraftII/Replays"
OUT="${ARCHIVE}/videos"
SUMMARY="${OUT}/SUMMARY.tsv"

export SC2PATH="/home/masterjet/StarCraftII"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

TARGET="${1:-}"; shift || true
DRY=0; FORCE=0
NEPISODE="${NEPISODE:-8}"       # 8 episodes ~= 84 s of footage; set 2 for a short clip
for a in "$@"; do
    case "$a" in
        --dry-run) DRY=1 ;;
        --force)   FORCE=1 ;;
        *) echo "unknown flag: $a" >&2; exit 2 ;;
    esac
done

# ---------------------------------------------------------------- the targets
# label | archive subdir | run dir | map | load_step (0 = final) | known score
JOBS=()
add() { JOBS+=("$1|$2|$3|$4|$5|$6"); }

case "$TARGET" in
  outlier|all)
    # Finding 1. 3s_vs_5z chosen features: seed 4 scored 0.7188 while seeds
    # 1/2/3/5 scored 0.9875/0.9881/0.9481/0.9831. That single seed is what
    # makes the variance inflation on this map significant (F-test p=0.044).
    # Kiting scenario: 3 Stalkers must outrun 5 Zealots.
    add 01_3s_vs_5z_chosenfeat_s4_FAILED  models_hard 3s_vs_5z_chosenfeat_s4 3s_vs_5z 0 0.7188
    add 02_3s_vs_5z_chosenfeat_s2_OK      models_hard 3s_vs_5z_chosenfeat_s2 3s_vs_5z 0 0.9881
    # baseline on the same map+seed, to separate "seed 4 is hard" from
    # "the mechanism broke on seed 4"
    add 03_3s_vs_5z_baseline_s4_CONTROL   models_hard 3s_vs_5z_baseline_s4   3s_vs_5z 0 0.9213
    # the fourth cell of the 2x2. Without baseline on seed 2 you cannot tell
    # whether the long evasive episodes belong to seed 4 or to the mechanism.
    add 08_3s_vs_5z_baseline_s2_CONTROL2  models_hard 3s_vs_5z_baseline_s2   3s_vs_5z 0 0.9775
    ;;
esac
case "$TARGET" in
  variance|all)
    # Finding 2. 5m_vs_6m: baseline spans 0.661-0.844 across seeds (SD 0.0735)
    # while chosen features spans 0.773-0.810 (SD 0.0141) -- a 27x variance
    # reduction, F-test p=0.0073, the one result that survives Bonferroni.
    # Focus-fire scenario: 5 Marines vs 6.
    add 04_5m_vs_6m_baseline_s1_WORST     models_hard 5m_vs_6m_baseline_s1   5m_vs_6m 0 0.6606
    add 05_5m_vs_6m_baseline_s5_BEST      models_hard 5m_vs_6m_baseline_s5   5m_vs_6m 0 0.8438
    add 06_5m_vs_6m_chosenfeat_s3_TIGHT   models_hard 5m_vs_6m_chosenfeat_s3 5m_vs_6m 0 0.7844
    add 07_5m_vs_6m_chosenfeat_s5_TIGHT   models_hard 5m_vs_6m_chosenfeat_s5 5m_vs_6m 0 0.7725
    ;;
esac

if [ ${#JOBS[@]} -eq 0 ]; then
    echo "usage: bash make_videos.sh {outlier|variance|all} [--dry-run] [--force]" >&2
    exit 2
fi

# ------------------------------------------------------------------ preflight
busy=$(pgrep -fc 'main\.py --config=(iql|qmix|mappo)' 2>/dev/null || true)
busy=${busy:-0}
if [ "$busy" -gt 0 ] && [ "$FORCE" -eq 0 ] && [ "$DRY" -eq 0 ]; then
    echo "REFUSING: $busy training process(es) still running." >&2
    echo "Each render launches SC2 and would steal CPU from them." >&2
    echo "Wait for them to finish, or pass --force if the machine is idle." >&2
    exit 1
fi

mkdir -p "$OUT"
[ -f "$SUMMARY" ] || printf 'label\tmap\tarm\tseed\tstep\tarchived_score\teval_8ep_won\tdead_allies\tdead_enemies\tep_length\tmp4\n' > "$SUMMARY"

echo "target=$TARGET  jobs=${#JOBS[@]}  episodes=$NEPISODE  dry_run=$DRY"
echo

n=0
for job in "${JOBS[@]}"; do
    IFS='|' read -r label subdir run map step score <<< "$job"
    n=$((n+1))
    mp4="${OUT}/${label}.mp4"

    # the run directory EPyMARL wrote, whose name contains a space and colons
    rundir=$(find "${ARCHIVE}/${subdir}/${run}/models" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -1)
    if [ -z "$rundir" ]; then
        echo "[$n/${#JOBS[@]}] SKIP $label -- no checkpoint dir under ${subdir}/${run}/models" >&2
        continue
    fi
    if [ -e "$mp4" ]; then
        echo "[$n/${#JOBS[@]}] SKIP $label -- $mp4 already exists"
        continue
    fi

    echo "[$n/${#JOBS[@]}] $label"
    echo "        map=$map  archived=$score  load_step=$step"
    echo "        ckpt=$(basename "$rundir")  steps available: $(ls "$rundir" | sort -n | tr '\n' ' ')"
    if [ "$DRY" -eq 1 ]; then echo; continue; fi

    # 1. evaluate the checkpoint and let SMAC write a replay.
    #    local_results_path points into the archive so these evaluation runs do
    #    not add sacred entries to ~/Projects/epymarl/results.
    log=$(mktemp)
    ( cd "$EPYMARL" && "$PY" src/main.py --config=qmix --env-config=sc2 with \
        "env_args.map_name=${map}" \
        use_rnn=True standardise_rewards=False \
        evaluate=True save_replay=True \
        "test_nepisode=${NEPISODE}" seed=1 \
        "load_step=${step}" \
        "local_results_path=${ARCHIVE}/eval_runs" \
        "checkpoint_path=${rundir}" ) > "$log" 2>&1 || {
            echo "        FAILED -- tail of log:" >&2; tail -15 "$log" >&2; continue; }

    replay=$(grep -oP 'Replay saved at: \K.*\.SC2Replay' "$log" | tail -1)
    won=$(grep -oP 'test_battle_won_mean:\s*\K[0-9.]+'  "$log" | tail -1)
    da=$(grep -oP  'test_dead_allies_mean:\s*\K[0-9.]+' "$log" | tail -1)
    de=$(grep -oP  'test_dead_enemies_mean:\s*\K[0-9.]+' "$log" | tail -1)
    el=$(grep -oP  'test_ep_length_mean:\s*\K[0-9.]+'   "$log" | tail -1)
    loaded=$(grep -oP 'Loading model from .*/\K[0-9]+'  "$log" | tail -1)

    if [ -z "${replay:-}" ] || [ ! -f "$replay" ]; then
        echo "        FAILED -- no replay written; log kept at $log" >&2; continue
    fi
    echo "        evaluated: won=${won} allies_lost=${da} enemies_killed=${de} len=${el} (step ${loaded})"

    # 2. render it. step_mul=1 means one frame per game loop, so the mp4 holds
    #    ALL $NEPISODE episodes back to back, not just the last.
    if ! "$PY" "${EPYMARL}/replay_to_video.py" "$replay" "$mp4" >/dev/null 2>&1; then
        echo "        render FAILED for $replay" >&2; continue
    fi

    arm=$(echo "$run" | sed -E 's/.*_(baseline|allfeat|chosenfeat)_s[0-9]+/\1/')
    sd=$(echo  "$run" | grep -oE 's[0-9]+$')
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$label" "$map" "$arm" "$sd" "${loaded:-?}" "$score" \
        "${won:-?}" "${da:-?}" "${de:-?}" "${el:-?}" "$(basename "$mp4")" >> "$SUMMARY"
    echo "        -> $mp4 ($(du -h "$mp4" | cut -f1))"
    rm -f "$log"
    echo
done

echo "done. videos in $OUT"
[ -f "$SUMMARY" ] && { echo; column -t -s $'\t' "$SUMMARY"; }

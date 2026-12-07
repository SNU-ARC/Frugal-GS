#!/usr/bin/env bash

# Run CLM-GS and GS-Scale training and evaluation for all six scenes.
#
# Defaults:
#   run_1: CLM seed 0, gsplat seed 42
#   run_2: CLM seed 1, gsplat seed 43
#   run_3: CLM seed 2, gsplat seed 44
#
# Usage:
#   DATA_ROOT=/path/to/3DGS bash scripts/run_full_quality_eval.sh
#   DATA_ROOT=/path/to/3DGS RUNS=1 bash scripts/run_full_quality_eval.sh
#   DATA_ROOT=/path/to/3DGS RUNS="1 2 3" bash scripts/run_full_quality_eval.sh
#   DATA_ROOT=/path/to/3DGS bash scripts/run_full_quality_eval.sh clm
#   DATA_ROOT=/path/to/3DGS bash scripts/run_full_quality_eval.sh gsplat
#   DATA_ROOT=/path/to/3DGS DRY_RUN=1 bash scripts/run_full_quality_eval.sh
#
# The script is sequential. Completed configurations are skipped. A non-empty
# result without valid final stats is deleted and rerun from the beginning.
# All outputs are stored under FINAL_ROOT/repetitions/run_N.

set -uo pipefail

MODE="${1:-all}"
case "${MODE}" in
    all|clm|gsplat) ;;
    *)
        printf 'Usage: %s [all|clm|gsplat]\n' "$0" >&2
        exit 2
        ;;
esac

PACKAGE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
FINAL_ROOT="${FINAL_ROOT:-${PACKAGE_ROOT}}"
CLM_ROOT="${CLM_ROOT:-${PACKAGE_ROOT}/code/clm_gs}"
GSPLAT_ROOT="${GSPLAT_ROOT:-${PACKAGE_ROOT}/code/gs_scale/examples}"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the directory containing the datasets}"
GPU="${GPU:-0}"
RUNS="${RUNS:-1 2 3}"
DRY_RUN="${DRY_RUN:-0}"
COLLECTOR="${PACKAGE_ROOT}/scripts/collect_repetition.py"
SEED_SCHEDULE="${PACKAGE_ROOT}/configs/final/repetitions.tsv"
export DATA_ROOT

overall_status=0

source_conda() {
    eval "$(conda shell.bash hook)"
}

seed_for_run() {
    local backend="$1"
    local run_number="$2"
    awk -F '\t' -v backend="${backend}" -v repetition="run_${run_number}" '
        NR > 1 && $1 == backend && $2 == repetition {
            print $3
            found = 1
            exit
        }
        END {
            if (!found) {
                exit 1
            }
        }
    ' "${SEED_SCHEDULE}"
}

drop_caches() {
    printf '3\n' | timeout 5s sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true
}

print_command() {
    local item
    for item in "$@"; do
        printf '%q ' "${item}"
    done
    printf '\n'
}

directory_has_content() {
    [ -d "$1" ] && [ -n "$(find "$1" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]
}

reset_incomplete_result() {
    local result_dir="$1"
    local log_file="$2"
    if ! directory_has_content "${result_dir}"; then
        return 0
    fi
    printf 'Removing incomplete result: %s\n' "${result_dir}"
    rm -rf -- "${result_dir}" || return 1
    rm -f -- "${log_file}" || return 1
}

expected_cameras() {
    case "$1" in
        rubble) printf '21\n' ;;
        building) printf '20\n' ;;
        lfls) printf '108\n' ;;
        sziit) printf '122\n' ;;
        sztu) printf '150\n' ;;
        aerial) printf '741\n' ;;
        *) return 1 ;;
    esac
}

metrics_file_valid() {
    local stats_file="$1"
    local expected_count="${2:-}"
    [ -f "${stats_file}" ] || return 1
    python - "${stats_file}" "${expected_count}" <<'PY'
import json
import math
import sys

path, expected_text = sys.argv[1:]
try:
    with open(path) as handle:
        data = json.load(handle)
    for name in ("psnr", "ssim", "lpips"):
        if not math.isfinite(float(data[name])):
            raise ValueError(name)
    if expected_text and int(data["num_cameras"]) != int(expected_text):
        raise ValueError("num_cameras")
except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
    raise SystemExit(1)
PY
}

clm_stats_exist() {
    local result_dir="$1"
    local expected_count="$2"
    metrics_file_valid "${result_dir}/stats/test_step200000.json" "${expected_count}"
}

gsplat_stats_exist() {
    local result_dir="$1"
    local expected_count="$2"
    local -a renders
    metrics_file_valid "${result_dir}/stats/val_step199999.json" || return 1
    shopt -s nullglob
    renders=("${result_dir}"/renders/val_step199999_*.png)
    shopt -u nullglob
    [ "${#renders[@]}" -eq "${expected_count}" ]
}

run_clm_one() {
    local run_number="$1"
    local seed="$2"
    local scene="$3"
    local variant="$4"
    local max_cap="$5"
    local run_dir="${FINAL_ROOT}/repetitions/run_${run_number}"
    local result_dir="${run_dir}/results/clm/${scene}/${variant}"
    local log_dir="${run_dir}/logs/clm/${scene}"
    local log_file="${log_dir}/${variant}.log"
    local expected_count
    local -a extra_args=()
    local -a command
    local status

    expected_count="$(expected_cameras "${scene}")" || return 1
    if clm_stats_exist "${result_dir}" "${expected_count}"; then
        printf 'Skipping completed run_%s CLM %s/%s\n' "${run_number}" "${scene}" "${variant}"
        return 0
    fi

    case "${variant}" in
        clm) ;;
        clm_ldr)
            extra_args=(
                --dataset_reordering
                --reorder_method ours
                --reorder_window 15
                --reorder_cos_threshold 0.9
                --reorder_overlap_min_ratio 0.1
                --reorder_start_points 8
                --reorder_random_seed 1
            )
            ;;
        clm_asa) extra_args=(--partial_sparse_adam) ;;
        clm_ldr_asa)
            extra_args=(
                --partial_sparse_adam
                --dataset_reordering
                --reorder_method ours
                --reorder_window 15
                --reorder_cos_threshold 0.9
                --reorder_overlap_min_ratio 0.1
                --reorder_start_points 8
                --reorder_random_seed 1
            )
            ;;
        *) printf 'Unknown CLM variant: %s\n' "${variant}" >&2; return 1 ;;
    esac
    if [ "${scene}" = "aerial" ] && [[ "${variant}" == *ldr* ]]; then
        extra_args+=(--reorder_downsample 0.1)
    fi
    if [ "${scene}" = "aerial" ]; then
        # Saving a 40M-Gaussian Aerial model causes a large host-memory spike.
        # The final evaluation metrics are written before this save and are the
        # artifacts used by the repetition collector, so keep those and skip
        # only the model serialization.
        extra_args+=(--do_not_save)
    fi

    command=(
        python -u train.py "${scene}"
        --bsz 8
        --seed "${seed}"
        --iterations 200000
        --mcmc
        --max_cap "${max_cap}"
        --test_iterations 200000
        --continue_after_measurement
        --model_path "${result_dir}"
        "${extra_args[@]}"
    )

    printf 'Running run_%s CLM %s/%s seed=%s\n' "${run_number}" "${scene}" "${variant}" "${seed}"
    if [ "${DRY_RUN}" = "1" ]; then
        printf 'EXPERIMENT_SEED=%q CUDA_VISIBLE_DEVICES=%q ' "${seed}" "${GPU}"
        print_command "${command[@]}"
        return 0
    fi

    reset_incomplete_result "${result_dir}" "${log_file}" || return 1
    mkdir -p "${log_dir}" "${result_dir}" || return 1
    drop_caches
    {
        printf 'run=run_%s backend=CLM-GS scene=%s variant=%s seed=%s gpu=%s\n' \
            "${run_number}" "${scene}" "${variant}" "${seed}" "${GPU}"
        printf 'command='
        print_command "${command[@]}"
    } > "${log_file}"
    EXPERIMENT_SEED="${seed}" CUDA_VISIBLE_DEVICES="${GPU}" \
        "${command[@]}" >> "${log_file}" 2>&1
    status=$?
    if [ "${status}" -ne 0 ] || ! clm_stats_exist "${result_dir}" "${expected_count}"; then
        printf 'Failed run_%s CLM %s/%s exit=%s log=%s\n' \
            "${run_number}" "${scene}" "${variant}" "${status}" "${log_file}" >&2
        return 1
    fi
    printf 'Finished run_%s CLM %s/%s\n' "${run_number}" "${scene}" "${variant}"
}

data_dir_for_scene() {
    case "$1" in
        rubble) printf '%s/mill19/rubble-pixsfm\n' "${DATA_ROOT}" ;;
        building) printf '%s/mill19/building-pixsfm\n' "${DATA_ROOT}" ;;
        lfls) printf '%s/GauU_Scene/LFLS\n' "${DATA_ROOT}" ;;
        sziit) printf '%s/GauU_Scene/SZIIT\n' "${DATA_ROOT}" ;;
        sztu) printf '%s/GauU_Scene/SZTU\n' "${DATA_ROOT}" ;;
        aerial) printf '%s/MatrixCity/aerial\n' "${DATA_ROOT}" ;;
        *) return 1 ;;
    esac
}

run_gsplat_one() {
    local run_number="$1"
    local seed="$2"
    local scene="$3"
    local variant="$4"
    local max_cap="$5"
    local run_dir="${FINAL_ROOT}/repetitions/run_${run_number}"
    local result_dir="${run_dir}/results/gsplat/${scene}/${variant}"
    local log_dir="${run_dir}/logs/gsplat/${scene}"
    local log_file="${log_dir}/${variant}.log"
    local data_dir
    local expected_count
    local trainer
    local -a extra_args=()
    local -a command
    local status

    data_dir="$(data_dir_for_scene "${scene}")" || return 1
    expected_count="$(expected_cameras "${scene}")" || return 1
    if [ ! -d "${data_dir}/sparse" ]; then
        printf 'Missing COLMAP sparse directory: %s/sparse\n' "${data_dir}" >&2
        return 1
    fi
    case "${variant}" in
        gs_scale) trainer=simple_trainer_hybrid_opt3.py ;;
        gs_scale_asa) trainer=simple_trainer_hybrid_opt3_partial_sparse_adam.py ;;
        *) printf 'Unknown gsplat variant: %s\n' "${variant}" >&2; return 1 ;;
    esac
    if [ "${scene}" = "aerial" ]; then
        extra_args+=(--do_not_save)
    fi

    if ! gsplat_stats_exist "${result_dir}" "${expected_count}"; then
        command=(
            python -u "${trainer}" "${scene}"
            --data_dir "${data_dir}"
            --batch_size 1
            --steps_scaler 1
            --max_steps 200000
            --eval_steps 200000
            --mcmc
            --max_cap "${max_cap}"
            --full_training
            --disable_viewer
            --result_dir "${result_dir}"
            "${extra_args[@]}"
        )

        printf 'Running run_%s gsplat %s/%s seed=%s\n' "${run_number}" "${scene}" "${variant}" "${seed}"
        if [ "${DRY_RUN}" = "1" ]; then
            printf 'EXPERIMENT_SEED=%q CUDA_VISIBLE_DEVICES=%q ' "${seed}" "${GPU}"
            print_command "${command[@]}"
            return 0
        fi

        reset_incomplete_result "${result_dir}" "${log_file}" || return 1
        mkdir -p "${log_dir}" "${result_dir}" || return 1
        drop_caches
        {
            printf 'run=run_%s backend=gsplat scene=%s variant=%s seed=%s gpu=%s\n' \
                "${run_number}" "${scene}" "${variant}" "${seed}" "${GPU}"
            printf 'command='
            print_command "${command[@]}"
        } > "${log_file}"
        EXPERIMENT_SEED="${seed}" CUDA_VISIBLE_DEVICES="${GPU}" \
            "${command[@]}" >> "${log_file}" 2>&1
        status=$?
        if [ "${status}" -ne 0 ] || ! gsplat_stats_exist "${result_dir}" "${expected_count}"; then
            printf 'Failed run_%s gsplat %s/%s exit=%s log=%s\n' \
                "${run_number}" "${scene}" "${variant}" "${status}" "${log_file}" >&2
            return 1
        fi
    else
        printf 'Skipping completed run_%s gsplat %s/%s\n' "${run_number}" "${scene}" "${variant}"
    fi

    printf 'Finished run_%s gsplat %s/%s\n' "${run_number}" "${scene}" "${variant}"
}

run_clm_repetition() {
    local run_number="$1"
    local seed
    local scene variant cap
    local -a configs=(
        'rubble:6000000'
        'building:8000000'
        'lfls:16000000'
        'sziit:13000000'
        'sztu:16000000'
        'aerial:40000000'
    )
    local -a variants=(clm clm_ldr clm_asa clm_ldr_asa)

    seed="$(seed_for_run "CLM-GS" "${run_number}")" || return 1
    conda activate clm_gs || return 1
    cd "${CLM_ROOT}" || return 1
    for config in "${configs[@]}"; do
        scene="${config%%:*}"
        cap="${config##*:}"
        for variant in "${variants[@]}"; do
            run_clm_one "${run_number}" "${seed}" "${scene}" "${variant}" "${cap}" || overall_status=1
        done
    done
    cd "${PACKAGE_ROOT}" || true
    conda deactivate
}

run_gsplat_repetition() {
    local run_number="$1"
    local seed
    local scene variant cap
    local -a configs=(
        'rubble:6000000'
        'building:8000000'
        'lfls:16000000'
        'sziit:13000000'
        'sztu:16000000'
        'aerial:40000000'
    )
    local -a variants=(gs_scale gs_scale_asa)

    seed="$(seed_for_run "Gs-SCale" "${run_number}")" || return 1
    conda activate gsplat || return 1
    cd "${GSPLAT_ROOT}" || return 1
    for config in "${configs[@]}"; do
        scene="${config%%:*}"
        cap="${config##*:}"
        for variant in "${variants[@]}"; do
            run_gsplat_one "${run_number}" "${seed}" "${scene}" "${variant}" "${cap}" || overall_status=1
        done
    done
    cd "${PACKAGE_ROOT}" || true
    conda deactivate
}

collect_repetition() {
    local run_number="$1"
    local clm_seed gsplat_seed
    local -a require_complete=()
    clm_seed="$(seed_for_run "CLM-GS" "${run_number}")" || return 1
    gsplat_seed="$(seed_for_run "Gs-SCale" "${run_number}")" || return 1
    if [ "${MODE}" = "all" ]; then
        require_complete=(--require-complete)
    fi
    python "${COLLECTOR}" "${FINAL_ROOT}/repetitions/run_${run_number}" \
        --clm-seed "${clm_seed}" \
        --gsplat-seed "${gsplat_seed}" \
        "${require_complete[@]}" || overall_status=1
}

source_conda

for run_number in ${RUNS}; do
    case "${run_number}" in
        1|2|3) ;;
        *) printf 'RUNS may contain only 1, 2, and 3; got %s\n' "${run_number}" >&2; exit 2 ;;
    esac

    printf '\n===== repetition run_%s =====\n' "${run_number}"
    if [ "${MODE}" = "all" ] || [ "${MODE}" = "clm" ]; then
        run_clm_repetition "${run_number}" || overall_status=1
    fi
    if [ "${MODE}" = "all" ] || [ "${MODE}" = "gsplat" ]; then
        run_gsplat_repetition "${run_number}" || overall_status=1
    fi
    if [ "${DRY_RUN}" != "1" ]; then
        collect_repetition "${run_number}"
    fi
done

if [ "${DRY_RUN}" = "1" ]; then
    printf '\nDry run only; no experiments were started.\n'
elif [ "${overall_status}" -eq 0 ]; then
    printf '\nAll requested repetitions completed successfully.\n'
else
    printf '\nSome configurations are incomplete; rerun the same command to resume.\n' >&2
fi

exit "${overall_status}"

#!/usr/bin/env bash
set -u

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd) || exit 1
dir=${DATASET_DIR:-data/MipNeRF360}
dir=${dir%/}
post_fix="_vggt_x"
args=()
while (($#)); do
    case "$1" in
        --post_fix) post_fix=${2-}; shift; (($#)) && shift ;;
        --post_fix=*) post_fix=${1#*=}; shift ;;
        *) args+=("$1"); shift ;;
    esac
done
if [[ -z $post_fix || $post_fix == */* ]]; then
    echo "Expected a nonempty --post_fix without a slash." >&2
    exit 2
fi

scenes=()
for scene in "$dir"/*; do
    [[ -d "$scene/images" ]] && scenes+=("$scene")
done
if ((${#scenes[@]} == 0)); then
    echo "No scenes with an images/ directory found under '$dir'." >&2
    exit 1
fi

# Resolve CUDA's device ordering and any inherited visibility mask to physical UUIDs.
visible=$(python -c 'import torch
for i in range(torch.cuda.device_count()):
    print("GPU-" + str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-"))') || exit 1
if [[ -z $visible ]]; then
    echo "PyTorch found no visible CUDA devices." >&2
    exit 1
fi

# Set COLMAP_ASSIGNED_GPU to a physical index or UUID to use that card even if occupied.
assigned=""
if [[ -n ${COLMAP_ASSIGNED_GPU:-} ]]; then
    assigned=$(nvidia-smi -i "$COLMAP_ASSIGNED_GPU" --query-gpu=uuid --format=csv,noheader) || exit 1
    if [[ $assigned != GPU-* || $assigned == *$'\n'* || $'\n'$visible$'\n' != *$'\n'"$assigned"$'\n'* ]]; then
        echo "The assigned GPU must be a single visible device." >&2
        exit 1
    fi
fi

declare -A jobs=() job_scenes=()
failed=0
wait_for_job() {
    local gpu=$1
    if ! wait "${jobs[$gpu]}"; then
        echo "Reconstruction failed for '${job_scenes[$gpu]}'." >&2
        failed=1
    fi
    unset 'jobs[$gpu]' 'job_scenes[$gpu]'
}

next=0
while ((next < ${#scenes[@]})); do
    devices=$(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits) || { failed=1; break; }
    busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { failed=1; break; }
    while IFS=', ' read -r gpu memory; do
        [[ $gpu == GPU-* && $memory =~ ^[0-9]+$ ]] || continue
        [[ $'\n'$visible$'\n' == *$'\n'"$gpu"$'\n'* ]] || continue
        if [[ -n ${jobs[$gpu]-} ]]; then
            kill -0 "${jobs[$gpu]}" 2>/dev/null && continue
            wait_for_job "$gpu"
        fi
        if [[ -n $assigned ]]; then
            [[ $gpu == "$assigned" ]] || continue
        else
            ((memory < 500)) || continue
            [[ $'\n'$busy$'\n' == *$'\n'"$gpu"$'\n'* ]] && continue
        fi
        scene=${scenes[$next]}
        echo "Starting '$scene' on $gpu"
        CUDA_VISIBLE_DEVICES="$gpu" python "$repo/demo_colmap.py" "${args[@]}" \
            --scene_dir "$scene" --post_fix "$post_fix" --shared_camera &
        jobs[$gpu]=$!
        job_scenes[$gpu]=$scene
        ((++next == ${#scenes[@]})) && break
    done <<< "$devices"
    ((next < ${#scenes[@]})) && sleep 10
done
for gpu in "${!jobs[@]}"; do
    wait_for_job "$gpu"
done
((failed == 0)) || exit 1
python "$repo/utils/gather_results.py" "$dir$post_fix" --format_float --result_filename eval_results.txt

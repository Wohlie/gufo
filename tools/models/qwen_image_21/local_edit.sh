#!/usr/bin/env bash
# Offline local run. No compose mutations, service management, or model installs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
tools=$PWD/tools/models/qwen_image_21
# Select a separately built candidate without replacing installed binaries.
build=${QWEN21_BUILD_DIR:-$PWD/build/qi21}
root=$PWD/build/comfy-base
: "${C:?Set C to the ComfyUI storage root}"
: "${M:?Set M to the Comfy-Org Qwen-Image-2.1 directory}"
lora=$C/models/loras/Qwen-Image-2.1-Lightning-4step.safetensors
nodes=$C/custom_nodes/WohlieQwen
case ${1:-} in
  serve)
    export GUFO_QWEN21_EDIT_CACHE=${GUFO_QWEN21_EDIT_CACHE:-1}
    exec "$build/gufo" serve image --model "$root" --served-model-name qwen-image-2.1-int8 \
      --host 127.0.0.1 --port 18189 --lora "lightning=$lora" --lora-default lightning:1 --log-level debug ;;
  test)
    "$build/qwen_image_21_weights_test" "$root"
    "$build/qwen_image_21_weight_upload_test" "$root"
    "$build/qwen_image_21_lora_test"
    "$build/qwen_image_21_test" "$root"
    exec "$build/qwen_image_21_kernel_test" "$root" "$lora" ;;
  comfy|reference|operators|trajectory) ;;
  *) echo 'Usage: local_edit.sh serve|test|comfy|reference|operators|trajectory' >&2; exit 2 ;;
esac
results=${RESULTS:-$PWD/build/q21-eval}
mkdir -p "$results"
results=$(realpath "$results")
workspace=/workspace/ComfyUI
container=(docker run --rm --pull=never --device /dev/kfd --device /dev/dri --group-add video
           --security-opt seccomp=unconfined --ulimit memlock=-1 --shm-size=1g
           -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e AITER_TRITON_ONLY=1
           -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE -e FLASH_ATTENTION_TRITON_AMD_AUTOTUNE=FALSE
           -e PYTHONDONTWRITEBYTECODE=1 -e COMFYUI_ENABLE_MIOPEN -e MIOPEN_FIND_MODE
           -v "$nodes:$workspace/custom_nodes/WohlieQwen:ro"
           --entrypoint /opt/venv/bin/python)
if [[ $1 == comfy ]]; then
  # Separate empty input/output/user area. Host networking is intentional:
  # both servers listen only on loopback, not on all Docker interfaces.
  mkdir -p "$results/input" "$results/output" "$results/user"
  exec "${container[@]}" --network host -e WOHLIE_GUFO_URL=http://127.0.0.1:18189 \
    -v "$results/input:$workspace/input" -v "$results/output:$workspace/output" \
    -v "$results/user:$workspace/user" -v "$C/user/default/workflows:$workspace/user/default/workflows:ro" \
    -v "$M/diffusion_models:$workspace/models/diffusion_models:ro" \
    -v "$M/text_encoders:$workspace/models/text_encoders:ro" -v "$M/vae:$workspace/models/vae:ro" \
    -v "$lora:$workspace/models/loras/${lora##*/}:ro" comfyui:latest main.py \
    --listen 127.0.0.1 --port 18195 --offline --disable-auto-launch --disable-metadata \
    --disable-all-custom-nodes --whitelist-custom-nodes WohlieQwen --highvram --use-flash-attention \
    "${@:2}"
fi
container+=(--network none -v "$M:/M:ro" -v "$lora:/lightning.safetensors:ro" -v "$results:/bench" -v "$tools:/probes:ro")
if [[ $1 == trajectory ]]; then
  # The single-reference input comes from a completed synthetic reference run.
  prompt=$(PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$tools" python3 -c 'from edit_replay import instruction; print(instruction(1))')
  rocprofv3 --kernel-trace --stats -d "$results/dispatch" -f csv -- \
    "$build/qwen_image_21_probe" "$root" "$results/trajectory" "$prompt" 640 4 \
    "$results/1-off-0-image_1.png" --trajectory --height 928 --guidance-scale 1 --seed 21021 \
    --lora "lightning=$lora" --lora-default lightning:1
  exec "${container[@]}" comfyui:latest /probes/matched_edit.py --highvram --use-flash-attention
fi
if [[ $1 == operators ]]; then
  hipcc -O3 -ffp-contract=off --offload-arch=gfx1151 -std=c++20 -I. -fPIC -shared \
    src/models/qwen_image_21/hip/convrot.hip "$tools/convrot_probe.hip" -o "$results/convrot.so"
  exec "${container[@]}" -e LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib \
    comfyui:latest /probes/check_convrot.py
fi
exec "${container[@]}" -e SAVE_SYNTHETIC=1 -e RUNS="${RUNS:-6}" -e CASES="${CASES:-1:off}" \
  -e TRACE_SHAPES -e REUSE_INPUTS -e STEPS comfyui:latest /probes/comfy_edit_profile.py --highvram --use-flash-attention

#!/bin/bash
# One-time setup on the login node (needs internet, the jobs then run offline).
# Every stage skips what is already there, so it can be rerun after a failure.
#
#   bash cluster/setup.sh                 # everything
#   bash cluster/setup.sh envs weights    # some stages: tools repos envs weights data check
#
# Needs about 70 GB: weights 45 GB, three Python envs 15 GB, VITON-HD test split 3 GB.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"

STAGES=("$@")
[ ${#STAGES[@]} -eq 0 ] && STAGES=(tools repos envs weights data check)
want() { [[ " ${STAGES[*]} " == *" $1 "* ]]; }

if want tools && ! command -v uv >/dev/null; then
  mkdir -p .tools/bin
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$ROOT/.tools/install" UV_NO_MODIFY_PATH=1 sh
  ln -sf "$(find "$ROOT/.tools/install" -name uv -type f | head -1)" .tools/bin/uv
fi

clone() {  # <name> <url> <commit>
  [ -d "repos/$1/.git" ] || git clone -q "$2" "repos/$1"
  git -C "repos/$1" -c advice.detachedHead=false checkout -q "$3"
}

if want repos; then
  mkdir -p repos
  clone CatVTON https://github.com/Zheng-Chong/CatVTON.git 7818397f25613beedb3d861a34769f607cfcf3b1
  clone OOTDiffusion https://github.com/levihsu/OOTDiffusion.git 13ef0faba266cdde9febc8ad39be2395bbb89d9c
  clone IDM-VTON https://github.com/yisol/IDM-VTON.git 0d5f3ec2d737487a9bb24e4100936ad254780383
fi

build_env() {  # <venv> <python version> <requirements file>
  [ -x "$1/bin/python" ] && return
  uv venv -q --python "$2" "$1"
  # shellcheck disable=SC2086
  uv pip install -q --python "$1/bin/python" $TORCH_SPEC --index-url "$TORCH_INDEX_URL"
  uv pip install -q --python "$1/bin/python" -r "$3"
}

if want envs; then
  build_env "$VENV_CATVTON" 3.12 cluster/requirements/catvton.txt
  build_env "$VENV_OOTD" 3.12 cluster/requirements/ootd.txt
  build_env "$VENV_IDM" 3.10 cluster/requirements/idm.txt
fi

if want weights; then
  "$VENV_CATVTON/bin/python" - <<'PY'
from huggingface_hub import snapshot_download

ootd = "repos/OOTDiffusion"
downloads = [
    dict(repo_id="booksforcharlie/stable-diffusion-inpainting",
         allow_patterns=["model_index.json", "scheduler/*", "unet/*"]),
    dict(repo_id="stabilityai/sd-vae-ft-mse"),
    dict(repo_id="zhengchong/CatVTON"),
    # only the HD (upper-body) checkpoint of OOTDiffusion
    dict(repo_id="levihsu/OOTDiffusion", local_dir=ootd,
         allow_patterns=[f"checkpoints/ootd/{p}" for p in (
             "model_index.json", "feature_extractor/*", "scheduler/*", "text_encoder/*",
             "tokenizer/*", "vae/*", "ootd_hd/*")]),
    dict(repo_id="openai/clip-vit-large-patch14", local_dir=f"{ootd}/checkpoints/clip-vit-large-patch14",
         allow_patterns=["*.json", "*.txt", "model.safetensors"]),
    # OpenPose body model for the pose axis
    dict(repo_id="lllyasviel/Annotators", local_dir=f"{ootd}/checkpoints/openpose/ckpts",
         allow_patterns=["body_pose_model.pth"]),
    # IDM-VTON without its preprocessing models, the dataset has densepose and masks
    dict(repo_id="yisol/IDM-VTON",
         allow_patterns=["model_index.json", "scheduler/*", "tokenizer/*", "tokenizer_2/*", "text_encoder/*",
                         "text_encoder_2/*", "image_encoder/*", "vae/*", "unet/*", "unet_encoder/*"]),
]
for d in downloads:
    print(d["repo_id"], flush=True)
    snapshot_download(**d)
PY
fi

if want data && [ ! -d "$DATA/agnostic-mask-catvton" ]; then
  mkdir -p data
  "$VENV_CATVTON/bin/python" -c "
from huggingface_hub import hf_hub_download
hf_hub_download('zhengchong/VITON-HD', 'zalando-hd-resized.tar.gz', repo_type='dataset', local_dir='data')"
  tar -xzf data/zalando-hd-resized.tar.gz -C data zalando-hd-resized/test zalando-hd-resized/test_pairs.txt
  rm -rf data/zalando-hd-resized.tar.gz data/.cache
fi

if want check; then
  missing=0
  while read -r pair _ person cloth; do
    [[ -z "$pair" || "$pair" == \#* ]] && continue
    for f in "image/$person.jpg" "cloth/$cloth.jpg" "agnostic-mask-catvton/$person.png" \
             "agnostic-mask/${person}_mask.png" "image-densepose/$person.jpg" \
             "image-parse-v3/$person.png" "openpose_json/${person}_keypoints.json"; do
      [ -f "$DATA/$f" ] || { echo "missing $DATA/$f"; missing=1; }
    done
  done < pairs.txt
  [ $missing -eq 0 ] && echo "all inputs present, next: bash cluster/submit.sh"
fi

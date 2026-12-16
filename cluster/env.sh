# Paths and caches, sourced by the other scripts. Everything stays inside the
# checkout: the home quota is small and the execute nodes see the same paths.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="${HF_HOME:-$ROOT/.hf_cache}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.uv_cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$ROOT/.uv_python}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
export PATH="$ROOT/.tools/bin:$PATH"

# cu124 wheels need NVIDIA driver 525 or newer. For an older driver set
# TORCH_INDEX_URL=https://download.pytorch.org/whl/cu118 before running setup.sh.
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
TORCH_SPEC="torch==2.6.0 torchvision==0.21.0"

DATA="$ROOT/data/zalando-hd-resized/test"
VENV_CATVTON="$ROOT/.venv"   # also runs the analysis
VENV_OOTD="$ROOT/.venv-ootd"
VENV_IDM="$ROOT/.venv-idm"

# Shared helpers for setup/<benchmark>.sh (sourced). Environments go to $ENVS (default <repo>/envs), upstream
# checkouts to $SRC (default <repo>/third_party). Needs uv (https://docs.astral.sh/uv/) and git.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENVS=${ENVS:-$REPO/envs}; SRC=${SRC:-$REPO/third_party}
mkdir -p "$ENVS" "$SRC"
command -v uv >/dev/null || { echo "install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
mkvenv() {   # mkvenv NAME PYTHON_VERSION -> $ENVS/NAME, activated
  [ -x "$ENVS/$1/bin/python" ] || uv venv -q -p "$2" "$ENVS/$1"
  export VIRTUAL_ENV=$ENVS/$1 PATH=$ENVS/$1/bin:$PATH
}
pin_checkout() {   # pin_checkout URL COMMIT DIR
  [ -d "$3/.git" ] || git clone -q "$1" "$3"
  git -C "$3" fetch -q origin && git -C "$3" checkout -q "$2"
}
apply_patch() {    # apply_patch DIR PATCH (idempotent)
  git -C "$1" apply --reverse --check "$2" 2>/dev/null || git -C "$1" apply "$2"
}
install_release() { uv pip install -q -e "$REPO"; }
done_msg() { echo "ready: $ENVS/$1/bin/python   next: $ENVS/$1/bin/python scripts/check_env.py --setting $2"; }

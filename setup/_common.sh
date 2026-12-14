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
robocasa_assets() {   # robocasa_assets CHECKOUT NAME...: RoboCasa's own asset archives, shared by its checkouts
  local models=$1/robocasa/models/assets store=${ROBOCASA_ASSETS:-$SRC/robocasa_assets} name parent url
  local box=https://utexas.box.com/shared/static
  local hub=https://huggingface.co/datasets/nvidia/PhysicalAI-DigitalCousin-Assets/resolve/1b018839a6da865dffecd3185fe054211bc71270
  for name in "${@:2}"; do
    parent=""
    case $name in
      textures) url=$box/otdsyfjontk17jdp24bkhy2hgalofbh4.zip ;;
      fixtures) url=$box/pobhbsjyacahg2mx8x4rm5fkz3wlmyzp.zip ;;
      generative_textures) url=$box/gf9nkadvfrowkb9lmkcx58jwt4d6c1g3.zip ;;
      objaverse) parent=objects/ url=$box/ejt1kc2v5vhae1rl4k5697i4xvpbjcox.zip ;;
      aigen_objs) parent=objects/ url=$box/os3hrui06lasnuvwqpmwn0wcrduh6jg3.zip ;;
      sketchfab | lightwheel) parent=objects/ url=$hub/$name.zip ;;
    esac
    if [ ! -d "$store/$parent$name" ]; then
      mkdir -p "$store/$parent" "$store/.unpack"
      curl -sfL --retry 3 -o "$store/.unpack/$name.zip" "$url"
      unzip -q -o "$store/.unpack/$name.zip" -x '__MACOSX/*' -d "$store/.unpack"
      mv "$store/.unpack/$name" "$store/$parent$name" && rm "$store/.unpack/$name.zip"
    fi
    mkdir -p "$models/$parent"
    if [ -d "$models/$parent$name" ] && [ ! -L "$models/$parent$name" ]; then   # the checkout tracks files there: add links
      cp -rsn "$(realpath "$store/$parent$name")" "$models/$parent" 2>/dev/null || true   # -n fails on skips in some versions
    else
      ln -sfn "$(realpath "$store/$parent$name")" "$models/$parent$name"
    fi
  done
}

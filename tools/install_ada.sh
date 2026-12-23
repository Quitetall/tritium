#!/usr/bin/env bash
# Publish an immutable local bundle after validating every ABI pin.
set -euo pipefail
src=${1:?path to images containing NAME/ptx/NAME.ptx, including qwen4}
arch=${TRITIUM_OXIDE_TARGET:-sm_89}
case "$arch" in sm_75|sm_80|sm_89) ;; *) echo "unsupported image target" >&2; exit 2 ;; esac
root=${XDG_DATA_HOME:-"$HOME/.local/share"}/tritium
mkdir -p "$root"
tmp=$(mktemp -d "$root/.install.XXXXXXXX")
trap '/usr/bin/rm -rf -- "$tmp"' EXIT
while read -r k _; do
  install -Dm644 "$src/$k/ptx/$k.ptx" "$tmp/images/$k/ptx/$k.ptx"
done <crates/tritium-cuda-kernels/modules.txt
python3 -B crates/tritium-cuda-kernels/launch_abi.py "$tmp/images" --target "${TRITIUM_OXIDE_TARGET:-sm_89}"
# Validate the optional qualification image too, without launching it.
export TRITIUM_OXIDE_TARGET="$arch" TRITIUM_CUDA_IMAGES="$tmp/images" TRITIUM_CUDA_BACKEND=rust
if compgen -e | grep -E '^TRITIUM_.*_PTX$|^TRITIUM_(CHECK_ONLY|NVCC_FREE)$' >/dev/null; then
  echo "unset explicit image and check-only overrides before installing" >&2
  exit 2
fi
timeout 440 cargo build --locked --release -p tritium-cuda --features device-loss-qualification
id=$(cd "$tmp/images" && sha256sum */ptx/*.ptx | sha256sum | cut -d' ' -f1)
if [[ -d "$root/$id" ]]; then
  diff -qr "$tmp/images" "$root/$id"
else
  /usr/bin/mv -T "$tmp/images" "$root/$id"
fi
ln -s "$id" "$tmp/$arch"
if [[ -e "$root/$arch" && ! -L "$root/$arch" ]]; then
  echo "refusing to replace existing directory" >&2
  exit 2
fi
/usr/bin/mv -Tf "$tmp/$arch" "$root/$arch"
echo "Installed $root/$arch -> $id"

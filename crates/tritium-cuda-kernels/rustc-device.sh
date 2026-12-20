#!/usr/bin/env bash
# Cargo includes dependency paths in its metadata hash. Give only this
# isolated device crate a path-independent identity for generated PTX names.
set -euo pipefail
args=("$@")
for i in "${!args[@]}"; do
    if [[ ${args[i]} == metadata=* && $i -gt 0 && ${args[i-1]} == -C ]]; then
        args[i]=metadata=tritium-oxide-sm89-v1
    fi
done
exec "${args[@]}"

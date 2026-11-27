#!/usr/bin/env bash
# Adds the pinned local Zig toolchain to PATH if system zig is not present.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -d "$SCRIPT_DIR/.toolchain/zig" ]; then
    export PATH="$SCRIPT_DIR/.toolchain/zig:$PATH"
fi

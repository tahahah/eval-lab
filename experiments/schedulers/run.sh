#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

tools="$PWD/dist/bakeoff"
mkdir -p "$tools/home"

snapshot() {
    local path="$tools/$1"
    if [[ ! -d "$path" ]]; then
        gh repo clone "$2" "$path" -- --no-checkout
    fi
    git -C "$path" archive --prefix="$1/" -o "$path.zip" "$3"
}

snapshot freesky christianderrico/Freesky ebce971d98cf40ce10acf29ae5369f2f4545f261
snapshot neocompute MannanB/NeoCompute 8ffa59859fec724b67731bd1225b6e9ee3f84a5b

# Keep the two candidate packages out of the production lockfile. The local
# schedulers and their children get neither user profiles nor cloud env vars.
uv run --locked --with "$tools/freesky.zip" --with "$tools/neocompute.zip" \
    sh -c 'exec env -i HOME="$1" PATH="$PATH" python -u experiments/schedulers/compare.py' \
    bakeoff "$tools/home"

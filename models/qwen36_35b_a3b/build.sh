#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$DIR/out}"
mkdir -p "$OUT"

python3 "$DIR/scripts/build_mixed_decode.py" --out "$OUT"
python3 "$DIR/scripts/build_mixed_step.py" --rows 128 --out "$OUT"
python3 "$DIR/scripts/build_mixed_step.py" --rows 256 --out "$OUT"
python3 "$DIR/scripts/build_verify_dflash_multi.py" --slots 2 --out "$OUT"
python3 "$DIR/scripts/build_verify_1blk.py" --mode 4x8_fp32 --out "$OUT"
python3 "$DIR/scripts/build_dflash_draft_multi.py" --slots 4 --out "$OUT"

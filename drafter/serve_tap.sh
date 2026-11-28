#!/bin/bash
# Tap server for training: every request is a full prefill, and tap_hook.py dumps the drafter's context taps.
# Stock SGLang flags (the serving patches used for the published numbers are not part of this release).
# Needs tap_hook.py applied to the SGLang source tree. Extra arguments pass through, e.g. --model-path DIR.
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
export INKLING_TAP_DUMP="${INKLING_TAP_DIR:-/dev/shm/taps}" SGLANG_DSPARK_DEBUG_DUMP=core,reqs
mkdir -p "$INKLING_TAP_DUMP"
# The tap hook needs every prefill to run eagerly: radix cache and prefill CUDA graphs off.
exec "$DIR/../serve/serve.sh" --disable-radix-cache --disable-prefill-cuda-graph --chunked-prefill-size 32768 --speculative-algorithm DSPARK "$@"

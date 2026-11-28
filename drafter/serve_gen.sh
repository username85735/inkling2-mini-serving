#!/bin/bash
# Generation / benchmark server: stock SGLang flags, DSpark speculative decoding. Extra arguments pass through,
# e.g. --model-path DIR for a model directory with a swapped drafter (see mkmodel.sh).
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
exec "$DIR/../serve/serve.sh" --speculative-algorithm DSPARK "$@"

#!/bin/bash
# Stock SGLang launch for Inkling 2 Mini (image: lmsysorg/sglang:inkling-2-mini). Extra arguments pass through.
# The published RTX PRO 6000 numbers used additional SM120 kernel patches that are NOT part of this release;
# this script launches stock SGLang. B200 numbers in the note used stock SGLang.
# For the shipping memory settings add: --swa-full-tokens-ratio 0.56 --max-mamba-cache-size 512 --mem-fraction-static 0.85
. "$(cd "$(dirname "$0")" && pwd)/keyenv.sh"
exec ${SGLANG_BIN:-sglang} serve --model-path thinkingmachines/Inkling-2-Mini --tp 1 --ep 1 --attention-backend fa4 --dtype bfloat16 --page-size 128 --grammar-backend xgrammar --reasoning-parser inkling --tool-call-parser inkling2 --host 127.0.0.1 --port 8000 --api-key "$INKLING_API_KEY" --admin-api-key "$INKLING_API_KEY" "$@"

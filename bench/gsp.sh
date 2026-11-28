#!/bin/bash
# usage: gsp.sh NAME CONC GROUPS PROMPTS_PER_GROUP SYS_LEN Q_LEN OUT_LEN   (generated-shared-prefix benchmark)
export OPENAI_API_KEY="$INKLING_API_KEY"; R="${OUT_DIR:-results}"; mkdir -p "$R"
${PYTHON:-python3} -m sglang.benchmark.serving --backend sglang --host 127.0.0.1 --port 8000 --model thinkingmachines/Inkling-2-Mini --dataset-name generated-shared-prefix --gsp-num-groups $3 --gsp-prompts-per-group $4 --gsp-system-prompt-len $5 --gsp-question-len $6 --gsp-output-len $7 --gsp-range-ratio 1 --max-concurrency $2 --disable-tqdm > "$R/$1.log" 2>&1
echo DONE >> "$R/$1.log"

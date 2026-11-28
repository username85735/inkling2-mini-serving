#!/bin/bash
P=sgl; P=${P}ang; pkill -f "$P serve"; sleep 10; pgrep -f "$P" >/dev/null && pkill -9 -f "$P"; sleep 3; nvidia-smi --query-gpu=memory.used --format=csv,noheader

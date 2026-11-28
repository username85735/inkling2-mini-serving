#!/bin/bash
# mkmodel.sh NEW_MTP.safetensors DIR : model dir = HF snapshot symlinks with the drafter swapped
# INKLING_SNAPSHOT: a Hugging Face snapshot directory of thinkingmachines/Inkling-2-Mini
S=${INKLING_SNAPSHOT:-$(ls -d ${HF_HOME:-$HOME/.cache/huggingface}/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/* | head -1)}; D=$2
rm -rf $D; mkdir -p $D; for f in $S/*; do ln -s $(readlink -f $f) $D/$(basename $f); done
rm $D/mtp.safetensors; cp $1 $D/mtp.safetensors; ls -la $D | head -20

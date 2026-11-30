# Inkling 2 Mini on one GPU

One graphics card, 64 conversations at once.

| | |
|---|---|
| One request | 227 tokens per second |
| 64 requests together | 2,838 tokens per second |
| Cost at full load | $0.165–0.263 per million tokens |

Measured on one RTX PRO 6000 at temperature 1.0, with the tuned weights linked below. Cost is
GPU rental only. Others report faster results on the same card; the note lists them.

The full story, with the method and the caveats, is at
[logitlogic.com/notes/inkling-2-mini-one-gpu](https://logitlogic.com/notes/inkling-2-mini-one-gpu/).

## Contents

- `drafter/` trains the small model that guesses ahead
- `serve/` starts the server
- `bench/` measures speed
- `figures/` draws the charts

The trained weights are on [Hugging Face](https://huggingface.co/archmag3/Inkling-2-Mini-DSpark-drafter-selfdistill).

## Please note

The numbers above also rely on patches that are not included here, so this code alone
will run slower. Those patches lower the precision of part of the model, and their
effect on quality has not been measured. Training made more guesses land, about 10%,
but changed speed very little. The script for prompts above 128,000 tokens is not included.

## Thanks

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini),
[SGLang](https://github.com/sgl-project/sglang),
[DSpark](https://arxiv.org/abs/2607.05147) and
[DFlash](https://arxiv.org/abs/2602.06036).

Apache-2.0.

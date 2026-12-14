# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): qwen3-4b-sft-1gpu
- Best-use tracks: modal, lovable
- Team lead: @Adwaitbytes
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

On one H100, a Qwen3-4B SFT step at short sequences is bound by kernel launches, and at long ones it spends memory bandwidth on passes it does not need. Four changes:

1. `GraphedDecoderCallback` (`halo/callbacks/graphed_decoder.py`, `halo/models/graphed_decoder.py`) captures the decoder's layer stack, forward and backward, as CUDA graphs at the first training step and replays them on every later step. A step that does not match the capture runs the stock forward: padded or packed rows, a new shape, eval or no-grad. It refuses at train begin under several devices, gradient accumulation, `torch.compile`, checkpointing, hooks, dropout, sliding windows or routed experts, and `HALO_DECODER_GRAPH=0` turns it off.
2. AdamWBF16's multi-tensor fused launch also runs on Hopper, so 256 bf16 tensors share one launch.
3. The single-process gradient clip hands its coefficient to AdamWBF16, which scales each gradient as it reads it, so the clip's own read and write of every gradient is gone.
4. transformers' causal-LM loss copies the bf16 logits to fp32 first. `halo/kernels/token_cross_entropy.py` reduces the bf16 logits in fp32 directly and writes the gradient in one pass: 24.0 ms to 6.6 ms for the loss's forward and backward at 12,288 tokens.

Graph against eager and the folded clip against torch's are bitwise equal (`tests/gpu/models/test_graphed_decoder.py`, `tests/cpu/trainers/test_single_process_clip.py`); the loss is bitwise equal to the fp32-copy path and its gradient within one bf16 rounding (`tests/gpu/kernels/test_token_cross_entropy.py`).

## Result

Gain 1.1639 (+16.39%) on the reference row, one H100: 14,875.4 to 17,313.7 tokens/s/GPU (geometric mean over the 7 points both sides fit, 3 interleaved repeats a side, seed 42, 100 steps, base `b33183ca`, head `1b86a954`). 7 of 7 points are outside noise, and every check passed on every repeat. Peak memory at the largest batches falls from 78.4 to 74.9 GiB.

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Speedup |
|---|---|---|---|
| seq 1k, batch 1 | 6,932.1 | 12,718.0 | 1.835 |
| seq 1k, batch 12 | 20,195.8 | 21,032.6 | 1.041 |
| seq 2k, batch 1 | 12,769.7 | 15,970.8 | 1.251 |
| seq 2k, batch 6 | 19,594.8 | 20,355.1 | 1.039 |
| seq 4k, batch 1 | 15,944.5 | 17,169.5 | 1.077 |
| seq 4k, batch 3 | 18,366.8 | 19,058.1 | 1.038 |
| seq 8k, batch 1 | 15,710.6 | 16,389.9 | 1.043 |

Seq 16k and 32k do not fit on the base or the head.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-1gpu --point 1024x1
```

One H100, about 2.1 minutes from a fresh clone. The whole row: `compare.py run qwen3-4b-sft-1gpu --base b33183caa566f75af85d7d9d71b53f28ac91bd47 --repeats 3`.

## What it builds on

- a-qedaudit/halo, commit [0483a0b9a95e](https://github.com/a-qedaudit/halo/commit/0483a0b9a95e): first to graph fixed-shape Qwen3 decoder training on one GPU. Our capture and its refusals are our own code.
- Gogo2015/halo [282d1e9f5a1f](https://github.com/Gogo2015/halo/commit/282d1e9f5a1f), tkharisov7/halo [9d93559a9646](https://github.com/tkharisov7/halo/commit/9d93559a9646) and valtteri-hashlist/halo [892a26652877](https://github.com/valtteri-hashlist/halo/commit/892a26652877): enabling AdamWBF16's multi-tensor launch on Hopper.

## Limits

Largest where a step is launch-bound: 1.83x at 1k x 1, 1.04x at 8k x 1, and 1.038x to 1.041x at the largest fitting batches, which hold 12,288 tokens, over the graph's 8,192-token bound, so their decoder runs eagerly and only the optimizer and loss changes help there. Single device, no gradient accumulation, dense decoders without sliding windows only for the graph; padded or packed batches and every shape other than the first run eagerly. The loss kernel serves only bf16 or fp16 logits on CUDA; anything else takes transformers' function. Measured on H100 only.

## Acknowledgment

- Rules read and accepted by: @Adwaitbytes, 2026-12-08

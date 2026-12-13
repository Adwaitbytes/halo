# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): qwen3-4b-sft-1gpu
- Best-use tracks: modal
- Team lead: @Adwaitbytes
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

On one H100, a Qwen3-4B SFT step at short sequences is bound by kernel launches. The GPU waits between the small kernels of 36 decoder layers and the optimizer's per-tensor launches. `GraphedDecoderCallback` (`halo/callbacks/graphed_decoder.py`, `halo/models/graphed_decoder.py`) captures the decoder's layer stack, forward and backward, as CUDA graphs at the first training step and replays them on every later step. The embedding, LM head and loss stay eager. A step that does not match the captured one runs the stock forward: padded or packed rows, a new shape, eval or no-grad. The callback refuses at train begin under several devices, gradient accumulation, `torch.compile`, checkpointing, hooks, dropout, sliding windows or routed experts, and `HALO_DECODER_GRAPH=0` turns it off. AdamWBF16's multi-tensor fused launch also runs on Hopper now, so 256 bf16 tensors share one launch. Losses and every gradient are bitwise equal to eager (`tests/gpu/models/test_graphed_decoder.py`).

## Result

Gain 1.1134 (+11.34%) on the reference row, one H100: 14,840.1 to 16,522.3 tokens/s/GPU (geometric mean over the 7 points both sides fit, 3 interleaved repeats a side, seed 42, 100 steps, base `b33183ca`). Every check passed on every repeat.

| Point | Base tokens/s/GPU | Head tokens/s/GPU |
|---|---|---|
| seq 1k, batch 1 | 7,001.1 | 11,494.1 |
| seq 1k, largest batch that fits (12) | 20,356.7 | 20,477.7 (within noise) |
| seq 2k, batch 1 | 12,111.2 | 14,991.0 |
| seq 2k, largest batch that fits (6) | 19,662.4 | 19,815.9 (within noise) |
| seq 4k, batch 1 | 16,059.0 | 16,581.0 |
| seq 4k, largest batch that fits (3) | 18,464.0 | 18,481.6 (within noise) |
| seq 8k, batch 1 and largest batch (1) | 15,751.6 | 15,919.0 |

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

The gain is largest where a step is launch-bound and fades with sequence length. Each largest fitting batch holds 12,288 tokens, over the graph's 8,192-token bound, so it runs eagerly and is within noise. Single device, no gradient accumulation, dense decoders without sliding windows only. Padded or packed batches, and every shape but the first, run eagerly. Measured on H100 only.

## Acknowledgment

- Rules read and accepted by: @Adwaitbytes, 2026-12-08

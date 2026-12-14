# Decoder CUDA graph

On a short single-device dense SFT step the GPU finishes kernels faster than the host issues them. Qwen3-4B launches
over a thousand kernels a step across its 36 layers, and at 1,024 tokens the GPU idles between them. The decoder
graph (`halo/models/graphed_decoder.py`, installed by `GraphedDecoderCallback` in `halo/callbacks/graphed_decoder.py`)
captures the layer stack, its rotary table and the final norm once, then replays the forward and the backward as one
launch each. The token embedding, the head and the loss stay eager: the graph's only input is the embedded batch and
its only output is the normed last hidden state.

## When it runs

`scripts/training/sft.py` registers the callback on every run. At train begin it refuses, and the run stays eager, when:

- the run spans more than one device, accumulates gradients over micro-batches, or runs `torch_compile`;
- the model has routed experts, or no `embed_tokens`/`layers`/`norm`/`rotary_emb` backbone;
- a layer attends through a sliding window, attention dropout is on, a layer checkpoints, or a module carries a hook,
  since a hook would run only at capture;
- `HALO_DECODER_GRAPH=0`.

Otherwise the first training step that qualifies is captured, and each later step that matches it replays. A step
qualifies when it holds at most `GRAPHED_DECODER_MAX_TOKENS` (8,192) tokens and every row is one whole causal sequence:
no padding in `attention_mask`, `position_ids` counting from 0, and varlen boundaries (`cu_seq_lens_*`,
`max_length_*`) only at the row edges. One host read a step checks the row markers. A step of another shape, or one
with a keyword the capture did not see, frees the graph and runs eagerly from then on, so a run whose shapes vary holds
no second copy of its activations.

Above 8,192 tokens a step is bound by its kernels, so a graph saves nothing and would keep its activations between
steps.

## Equivalence and memory

A replay runs the captured kernels on the step's own inputs: `tests/gpu/models/test_graphed_decoder.py` holds the loss
and every parameter gradient bitwise equal to the eager step's over fresh batches, and a padded step after the capture
runs eagerly and frees the graph. The backward's gradient buffers become the parameters' `.grad`, which is why
gradient accumulation is refused: a second micro-batch's replay would rewrite the first one's gradients. The graph
adds no second copy of the gradients; the activations live in the graph's own memory pool between steps.

## Measured

Qwen3-4B on one H100, row `qwen3-4b-sft-1gpu`, the graph on against `HALO_DECODER_GRAPH=0` on the same commit, two
rounds each:

| Point | Graph on, tokens/s | Graph off, tokens/s |
|---|---|---|
| 1,024 × 1 | 11,189 and 11,174 | 9,125 and 8,666 |
| 2,048 × 1 | 14,287 and 14,214 | 12,788 and 13,710 |

The gain falls as a step's kernels grow. Each largest batch that fits holds 12,288 tokens, over the bound, so it runs
eagerly.

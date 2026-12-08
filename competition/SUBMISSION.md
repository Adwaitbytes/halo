# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @Adwaitbytes
- Branch of the public fork that holds the final code: opt-mistral

## What changed and why

Halo's raw-text bake called the tokenizer once per document and then ran a second full pass, a row filter, only to
drop empty documents. The text map now takes batches: a fast tokenizer whose Rust backend carries no truncation or
padding of its own encodes the batch with `encode_batch_fast`, skipping the offsets and masks `__call__` builds and
discards; any other tokenizer is still called once per document. Empty documents are dropped inside the map, so the
filter pass is gone, and a packed bake no longer builds the `attention_mask` its packer removes. The token ids are
unchanged, and every model's raw-text bake takes the change.

## Result

4,375,372.5 → 7,076,039.5 text-tokens/s, text-tokens per second over the whole pinned text sample, on 16 pinned CPUs. Reference row `mistral-small-4-tokenization-cpu16`,
measured with `compare.py run` in the public `halo:hopper-1.3.0` image on a Modal H100 node with 16 CPUs,
3 repeats per side, base and head interleaved; the batch digests match the base commit.
- whole sample: 4,375,372.5 → 7,076,039.5 text-tokens/s

The same commit also speeds up the whole bake that this tokenize stage is part of. On the track's data-processing row `mistral-small-4-data-processing-cpu16` (prepare_dataset.py --mode text --pack_sequences over the same 100,000 rows: tokenize, pack and write, judged by input rows per second), measured the same way: from 3,782.0 to 5,596.6 rows/s, a gain of 1.480, with the inputs, batch digests, cold launches and whole launch checks passing on every repeat. The kit's result is `competition/results/mistral-small-4-data-processing-cpu16/result.json`; it was measured at head d60ba852, which holds the same code as this branch.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

One node, no GPU work (a CPU row; measured on an H100 node), about 1.5 minutes from an empty scratch root.

## What it builds on

Nothing beyond Halo and the `tokenizers` library's own `encode_batch_fast`.

## Limits

Covers `--mode text`; chat and VLM bakes keep their row maps. A tokenizer without a Rust backend, or one whose backend
truncates or pads, takes the per-document call and gains only the dropped filter pass and mask.

## Acknowledgment

- Rules read and accepted by: @Adwaitbytes, 2026-12-08

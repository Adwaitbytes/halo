# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): gpt-oss-20b-weight-sync-ep2
- Best-use tracks: modal
- Team lead: @Adwaitbytes
- Branch of the public fork that holds the final code: ws-sync

## What changed and why

The trainer pushes its weights to vLLM in chunks. For each chunk it waited for the engine to load it before it
gathered and snapshotted the next one, so the two sides took turns. In `halo/weight_sync/update_stream.py`, past the
first chunk the trainer now waits for a chunk's answer only right before the next declare or the close. The engine
loads chunk k while the trainer stages chunk k+1.

At most one chunk is unconfirmed, and the engine sees the same requests in the same order. The first chunk is still confirmed at once, so a failed first chunk stays
replayable, and a later failure still leaves the engine paused and refused, as before. The vLLM and SGLang clients and
the multi-server group share the change.

With the loads overlapped, the HTTP round trip each chunk costs is what is left between them. So
`halo/weight_sync/chunking.py` doubles the default chunk budget from 1 GiB to 2 GiB, and gpt-oss-20b at EP=2 goes out
in 26 chunks instead of 52. The cost is one more GiB held on the forwarding rank at its peak. In a sweep on 3x H100 with
the overlap on, a push took 0.576 s at 1 GiB, 0.496 s and 0.477 s at 2 GiB, and 0.506 s at 4 GiB, so 4 GiB buys nothing
more.

For the Modal track, `human-docs/modal.md` gains a recipe for online GRPO on Modal, which it did not have: the
trainer image with the vLLM image's packages in a virtual environment of their own, the server on GPU 0 and the
trainer on the rest of one node. A run of it on 2x H100 trained Qwen3-4B on GSM8K for 8 steps, with every weight push
accepted by the server. White Circle's own pull request for the same layout, whitecircle/halo#447, came out on Dec 7,
while this one was being built. This recipe was written separately and adds a check theirs lacks: with the smoke config
as shipped, every completion is clipped, so reward and gradient stay at 0. The run here uses longer completions and 8
generations per prompt, and takes a real gradient step (loss 0.404, grad_norm 8.31).
The guide also gains a section on running the reference benchmarks on Modal: a short app that runs `compare.py`
unchanged in the trainer image, one container per row, which is how the tokenization rows of this work's other entries
were measured.

## Result

Measured on the row `gpt-oss-20b-weight-sync-ep2` on 3x H200: a fresh vLLM 0.32.0 server on GPU 0 per launch and the
EP=2 trainer on GPUs 1-2. Each side ran 3 interleaved launches of 20 steps at seed 42, scored by `rl_metrics.py --sync`
and `compare.py rl`.

- steps 3 to 20: 1.20 syncs/s at the base, 1.81 with the change, a gain of 1.504. Seconds per sync, launch by launch:
  base 0.832, 0.835, 0.783; head 0.566, 0.553, 0.530. Head commit 094fdc55; the commits after it change only tests,
  docs and the submission files. The overlap alone, measured the same way at commit 8f29249d, gave 1.263.

Every check passed on every repeat: workload, reward, logprob_gap, generation_length. A push profile on 3x H100 put the
full push at 0.706 s and 0.712 s at the base and 0.563 s and 0.555 s with the change. There an unchanged push left
served log-probs bit-identical on both sides.

## How to reproduce

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --output_dir=<empty dir> --attn_implementation=flex_attention
```

3 GPUs of one H200 node: a fresh vLLM server on GPU 0 for each launch, started as the row's notes in
`scripts/benchmarks/reference/rows.yaml` give it, and the trainer on GPUs 1-2. A launch takes about 5 minutes.

## What it builds on

Nothing beyond Halo itself.

## Limits

The gain is the time the trainer sat idle while the engine loaded each chunk, so it shrinks with fewer chunks or a
short engine load. The engine's own load runs in the vLLM image and is untouched. At most one chunk is in
flight, so the push holds no more memory than before. A later chunk's failure now surfaces at the next declare or
before the close, with the same outcome as before. Timed on vLLM with one server on one node; the SGLang client and
the multi-server group take the same path and pass the CPU suite but were not timed.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Adwaitbytes, 2026-12-08

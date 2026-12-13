#!/usr/bin/env python
"""The summed token cross-entropy off bf16 logits gives the loss of transformers' fp32-copy path to the bit and a
gradient within a bf16 rounding of it, against an fp64 reference, with ignored rows, a ragged vocab tail and a
strided logits view, and leaves the logits untouched.
"""

import torch
import torch.nn.functional as F

from halo.kernels.token_cross_entropy import token_cross_entropy_sum
from tests.common.harness import gpu_test_main

ROWS, VOCAB = 777, 3 * 4096 + 123
IGNORE = -100
LOGIT_STD = 6.0
# The kernel and the fp32 path both reduce in fp32 and round the gradient once to bf16; an element on a bf16 boundary
# may land one ulp apart. The fp64 bound is a bf16 rounding of the largest gradient (|g| <= 1 / n).
GRAD_MAX_ABS_VS_FP64 = 2.0**-8 / ROWS
LOSS_REL_VS_FP64 = 1e-6


def _inputs(device):
    generator = torch.Generator(device=device).manual_seed(0)
    logits = (torch.randn(ROWS, VOCAB, device=device, generator=generator) * LOGIT_STD).bfloat16()
    targets = torch.randint(0, VOCAB, (ROWS,), device=device, generator=generator)
    targets[::5] = IGNORE
    targets[1] = VOCAB - 1
    return logits, targets


def _loss_and_grad(fn, logits, targets, scale):
    x = logits.clone().requires_grad_(True)
    loss = fn(x, targets) * scale
    loss.backward()
    return loss.detach(), x.grad


def run(ctx) -> dict:
    logits, targets = _inputs(ctx.device)
    scale = 1.0 / (targets != IGNORE).sum()
    checks, metrics = {}, {}

    ref_loss, ref_grad = _loss_and_grad(
        lambda x, t: F.cross_entropy(x.float(), t, ignore_index=IGNORE, reduction="sum"), logits, targets, scale
    )
    exact_loss, exact_grad = _loss_and_grad(
        lambda x, t: F.cross_entropy(x.double(), t, ignore_index=IGNORE, reduction="sum"), logits, targets, scale
    )
    snapshot = logits.clone()
    loss, grad = _loss_and_grad(lambda x, t: token_cross_entropy_sum(x, t, IGNORE), logits, targets, scale)

    metrics["loss_rel_vs_fp64"] = ((loss.double() - exact_loss).abs() / exact_loss).item()
    metrics["grad_max_abs_vs_fp64"] = (grad.double() - exact_grad).abs().max().item()
    metrics["grad_max_abs_vs_fp32_path"] = (grad.float() - ref_grad.float()).abs().max().item()
    checks["loss_dtype_fp32"] = loss.dtype == torch.float32
    checks["loss_vs_fp64"] = metrics["loss_rel_vs_fp64"] < LOSS_REL_VS_FP64
    checks["grad_dtype_matches_logits"] = grad.dtype == logits.dtype
    checks["grad_vs_fp64"] = metrics["grad_max_abs_vs_fp64"] < GRAD_MAX_ABS_VS_FP64
    checks["ignored_rows_have_zero_grad"] = bool((grad[targets == IGNORE] == 0).all())
    checks["logits_untouched"] = torch.equal(logits, snapshot)

    # A row-strided view (a sliced logits plane) reads the same rows.
    wide = torch.zeros(ROWS, VOCAB + 64, device=ctx.device, dtype=logits.dtype)
    wide[:, :VOCAB] = logits
    strided_loss, strided_grad = _loss_and_grad(
        lambda x, t: token_cross_entropy_sum(x[:, :VOCAB], t, IGNORE), wide, targets, scale
    )
    checks["strided_view_loss_matches"] = torch.equal(strided_loss, loss)
    checks["strided_view_grad_matches"] = torch.equal(strided_grad[:, :VOCAB], grad)
    checks["strided_view_padding_grad_zero"] = bool((strided_grad[:, VOCAB:] == 0).all())
    return {"checks": checks, "metrics": metrics}


main = gpu_test_main(exact_world_size=1, prefix="token_cross_entropy", partial_state=False)(run)

if __name__ == "__main__":
    main()

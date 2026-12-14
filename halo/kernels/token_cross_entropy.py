"""Summed token cross-entropy straight off half-precision logits: one fp32 logsumexp pass forward and one gradient pass
backward, with the logits left as they are, where an fp32 copy of the ``[tokens, vocab]`` plane costs several times
that traffic."""

import torch
import triton
import triton.language as tl

_BLOCK_VOCAB = 4096


# The token count changes with the batch's shape; specialized, each would compile its own binary mid-step.
@triton.jit(do_not_specialize=["n_vocab", "ignore_index"])
def _logsumexp_loss_kernel(
    logits_ptr,
    targets_ptr,
    lse_ptr,
    loss_ptr,
    stride_row,
    n_vocab,
    ignore_index,
    BLOCK_VOCAB: tl.constexpr,
):
    # int64, as rows * stride can exceed 2**31.
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * stride_row
    running_max = tl.full((), float("-inf"), tl.float32)
    running_sum = tl.full((), 0.0, tl.float32)
    for start in range(0, n_vocab, BLOCK_VOCAB):
        cols = start + tl.arange(0, BLOCK_VOCAB)
        block = tl.load(row_ptr + cols, mask=cols < n_vocab, other=float("-inf")).to(tl.float32)
        block_max = tl.maximum(running_max, tl.max(block, axis=0))
        running_sum = running_sum * tl.exp(running_max - block_max) + tl.sum(tl.exp(block - block_max), axis=0)
        running_max = block_max
    lse = running_max + tl.log(running_sum)
    tl.store(lse_ptr + row, lse)
    target = tl.load(targets_ptr + row)
    if target == ignore_index:
        tl.store(loss_ptr + row, 0.0)
    else:
        tl.store(loss_ptr + row, lse - tl.load(row_ptr + target).to(tl.float32))


@triton.jit(do_not_specialize=["n_vocab", "ignore_index"])
def _logits_grad_kernel(
    logits_ptr,
    targets_ptr,
    lse_ptr,
    grad_out_ptr,
    grad_ptr,
    stride_row,
    n_vocab,
    ignore_index,
    BLOCK_VOCAB: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_VOCAB + tl.arange(0, BLOCK_VOCAB)
    mask = cols < n_vocab
    target = tl.load(targets_ptr + row)
    logits = tl.load(logits_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
    probs = tl.exp(logits - tl.load(lse_ptr + row))
    grad = (probs - tl.where(cols == target, 1.0, 0.0)) * tl.load(grad_out_ptr)
    grad = tl.where(target == ignore_index, 0.0, grad)
    tl.store(grad_ptr + row * n_vocab + cols, grad.to(grad_ptr.dtype.element_ty), mask=mask)


class _TokenCrossEntropySum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, targets: torch.Tensor, ignore_index: int) -> torch.Tensor:
        rows, vocab = logits.shape
        lse = torch.empty(rows, dtype=torch.float32, device=logits.device)
        losses = torch.empty(rows, dtype=torch.float32, device=logits.device)
        _logsumexp_loss_kernel[(rows,)](
            logits, targets, lse, losses, logits.stride(0), vocab, ignore_index, BLOCK_VOCAB=_BLOCK_VOCAB
        )
        ctx.save_for_backward(logits, targets, lse)
        ctx.ignore_index = ignore_index
        return losses.sum()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        logits, targets, lse = ctx.saved_tensors
        rows, vocab = logits.shape
        grad = torch.empty((rows, vocab), dtype=logits.dtype, device=logits.device)
        _logits_grad_kernel[(rows, triton.cdiv(vocab, _BLOCK_VOCAB))](
            logits,
            targets,
            lse,
            grad_out.to(torch.float32).contiguous(),
            grad,
            logits.stride(0),
            vocab,
            ctx.ignore_index,
            BLOCK_VOCAB=_BLOCK_VOCAB,
        )
        return grad, None, None


def token_cross_entropy_sum(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int) -> torch.Tensor:
    """``F.cross_entropy(logits.float(), targets, ignore_index=ignore_index, reduction="sum")`` for 2-D CUDA ``logits``
    with a unit-stride vocab dim, computed in fp32 without materializing the fp32 copy; the gradient comes back in
    ``logits``' dtype."""
    if logits.stride(-1) != 1:
        logits = logits.contiguous()
    return _TokenCrossEntropySum.apply(logits, targets.contiguous(), ignore_index)

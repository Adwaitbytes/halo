#!/usr/bin/env python
"""On one process the clip hands torch's own coefficient to AdamWBF16 instead of scaling every gradient, and the
step lands on the same bits as torch's clip followed by the step; anything else keeps the accelerator's clip."""

import pytest
import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin

MAX_NORM = 1.0


class _Accelerator:
    def __init__(self, scaler=None):
        self.scaler = scaler
        self.base_calls = 0

    def clip_grad_norm_(self, parameters, max_norm, norm_type=2):
        self.base_calls += 1
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type=norm_type)


class _Trainer(GradientClippingMixin):
    def __init__(self, accelerator, optimizer):
        self.accelerator = accelerator
        self.optimizer = optimizer


def _params(seed: int) -> list[nn.Parameter]:
    generator = torch.Generator().manual_seed(seed)
    params = []
    for shape in ((64, 32), (32,), (7, 5)):
        p = nn.Parameter(torch.randn(shape, generator=generator).to(torch.bfloat16))
        p.grad = (torch.randn(shape, generator=generator) * 3).to(torch.bfloat16)
        params.append(p)
    return params


def _adamw(params):
    return AdamWBF16([(f"p{i}", p) for i, p in enumerate(params)], lr=1e-2, weight_decay=0.1)


def _installed(params, optimizer, accelerator=None) -> tuple[_Trainer, _Accelerator]:
    accelerator = accelerator or _Accelerator()
    trainer = _Trainer(accelerator, optimizer)
    trainer._install_single_process_clip()
    return trainer, accelerator


def test_deferred_step_matches_clip_then_step_bit_for_bit():
    reference, deferred = _params(0), _params(0)
    reference_norm = torch.nn.utils.clip_grad_norm_(reference, MAX_NORM)
    _adamw(reference).step()

    optimizer = _adamw(deferred)
    _, accelerator = _installed(deferred, optimizer)
    grads_before = [p.grad.clone() for p in deferred]
    norm = accelerator.clip_grad_norm_(deferred, MAX_NORM)
    assert all(torch.equal(p.grad, g) for p, g in zip(deferred, grads_before, strict=True))
    optimizer.step()

    assert accelerator.base_calls == 0
    assert torch.equal(norm, reference_norm)
    for got, want in zip(deferred, reference, strict=True):
        assert torch.equal(got, want)


def test_another_optimizer_keeps_the_accelerator_clip():
    params = _params(1)
    _, accelerator = _installed(params, torch.optim.AdamW(params))
    grads_before = [p.grad.clone() for p in params]
    accelerator.clip_grad_norm_(params, MAX_NORM)
    assert accelerator.base_calls == 1
    assert not torch.equal(params[0].grad, grads_before[0])


def test_a_loss_scaler_keeps_the_accelerator_clip():
    params = _params(2)
    _, accelerator = _installed(params, _adamw(params), _Accelerator(scaler=object()))
    accelerator.clip_grad_norm_(params, MAX_NORM)
    assert accelerator.base_calls == 1


def test_disabled_clipping_keeps_the_accelerator_clip():
    params = _params(3)
    _, accelerator = _installed(params, _adamw(params))
    accelerator.clip_grad_norm_(params, 0.0)
    assert accelerator.base_calls == 1


def test_a_clip_another_path_installed_is_left_in_place():
    params = _params(4)
    accelerator = _Accelerator()

    def installed_clip(parameters, max_norm, norm_type=2):
        return torch.zeros(())

    accelerator.clip_grad_norm_ = installed_clip
    _installed(params, _adamw(params), accelerator)
    assert accelerator.clip_grad_norm_ is installed_clip


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

#!/usr/bin/env python
"""The decoder CUDA graph against the eager forward on a small Qwen3 in bf16: every replayed step gives the eager loss
and every parameter's eager gradient, fresh inputs included, and a padded step after the capture runs eagerly and
frees the graph."""

import copy

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.models.graphed_decoder import GraphedDecoder
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
BATCH, SEQ, VOCAB = 2, 256, 512


def _model() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=32,
        attn_implementation="sdpa",
    )
    return Qwen3ForCausalLM(config).to(DEV, torch.bfloat16).train()


def _step(model, ids, attention_mask=None):
    """``(loss, {name: grad})`` of one forward and backward, gradients cleared first."""
    model.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, attention_mask=attention_mask, labels=ids).loss
    loss.backward()
    return loss.detach(), {name: p.grad.detach().clone() for name, p in model.named_parameters()}


def _worst_gap(eager, graphed) -> float:
    return max((eager[name].float() - graphed[name].float()).abs().max().item() for name in eager)


def check_replays_match_eager() -> None:
    eager = _model()
    graphed_model = copy.deepcopy(eager)
    graph = GraphedDecoder(graphed_model.model)
    try:
        for step in range(3):
            ids = torch.randint(0, VOCAB, (BATCH, SEQ), device=DEV, generator=torch.Generator(DEV).manual_seed(step))
            eager_loss, eager_grads = _step(eager, ids)
            graphed_loss, graphed_grads = _step(graphed_model, ids)
            assert graph.captured, f"step {step} ran eagerly"
            gap = _worst_gap(eager_grads, graphed_grads)
            log(f"step {step}: loss {eager_loss.item():.6f} vs {graphed_loss.item():.6f}, worst grad gap {gap:.3g}")
            assert torch.equal(eager_loss, graphed_loss), (eager_loss.item(), graphed_loss.item())
            assert gap == 0.0, gap
    finally:
        graph.remove()


def check_a_padded_step_runs_eagerly_and_frees_the_graph() -> None:
    eager = _model()
    graphed_model = copy.deepcopy(eager)
    graph = GraphedDecoder(graphed_model.model)
    try:
        ids = torch.randint(0, VOCAB, (BATCH, SEQ), device=DEV, generator=torch.Generator(DEV).manual_seed(7))
        _step(graphed_model, ids)
        assert graph.captured
        mask = torch.ones(BATCH, SEQ, dtype=torch.long, device=DEV)
        mask[1, SEQ // 2 :] = 0
        eager_loss, eager_grads = _step(eager, ids, mask)
        graphed_loss, graphed_grads = _step(graphed_model, ids, mask)
        assert not graph.captured, "a padded step kept the graph"
        assert torch.equal(eager_loss, graphed_loss), (eager_loss.item(), graphed_loss.item())
        assert _worst_gap(eager_grads, graphed_grads) == 0.0
    finally:
        graph.remove()


@gpu_test_main(exact_world_size=1, prefix="graphed_decoder", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "replays_match_eager", check_replays_match_eager)
    record_check(checks, "padded_step_runs_eagerly", check_a_padded_step_runs_eagerly_and_frees_the_graph)
    return {"checks": checks}


if __name__ == "__main__":
    run()

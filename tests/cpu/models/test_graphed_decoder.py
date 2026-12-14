#!/usr/bin/env python
"""Which steps the decoder CUDA graph serves and which runs it refuses: a step it served wrongly would train a padded or
packed row as one dense causal sequence."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3MoeConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model

from halo.callbacks import graphed_decoder as graphed_callback
from halo.models import graphed_decoder as graphed_module
from halo.models.graphed_decoder import GraphedDecoder, graph_refusal

SEQ = 16


def _tiny_qwen3(**overrides) -> Qwen3Model:
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        **overrides,
    )
    return Qwen3Model(config).train()


def _ids(batch: int = 1) -> torch.Tensor:
    return torch.zeros(batch, SEQ, dtype=torch.long)


def _refusal(decoder: GraphedDecoder, ids, attention_mask=None, position_ids=None, **kwargs) -> str | None:
    return decoder._step_refusal(ids, attention_mask, position_ids, kwargs)


@pytest.fixture
def decoder():
    graph = GraphedDecoder(_tiny_qwen3(), max_tokens=4 * SEQ)
    yield graph
    graph.remove()


def test_a_whole_row_with_every_marker_the_collator_passes_is_served(decoder):
    rows = torch.tensor([0, SEQ, 2 * SEQ], dtype=torch.int32)
    assert (
        _refusal(
            decoder,
            _ids(2),
            attention_mask=torch.ones(2, SEQ, dtype=torch.long),
            position_ids=torch.arange(SEQ).expand(2, SEQ),
            cu_seq_lens_q=rows,
            cu_seq_lens_k=rows,
            max_length_q=SEQ,
            max_length_k=SEQ,
            cache=None,
            use_cache=False,
            num_items_in_batch=torch.tensor(2 * SEQ),
        )
        is None
    )


@pytest.mark.parametrize(
    ("markers", "reason"),
    [
        ({"attention_mask": torch.cat([torch.ones(1, SEQ - 3), torch.zeros(1, 3)], 1)}, "padded or packed"),
        ({"position_ids": torch.cat([torch.arange(8), torch.arange(SEQ - 8)]).unsqueeze(0)}, "padded or packed"),
        ({"cu_seq_lens_q": torch.tensor([0, 8, SEQ], dtype=torch.int32)}, "2 documents for 1 rows"),
        ({"max_length_q": 8}, "not the row length"),
    ],
    ids=["padding", "restarted-positions", "two-documents", "short-document"],
)
def test_a_padded_or_packed_row_runs_eagerly(decoder, markers, reason):
    assert reason in _refusal(decoder, _ids(), **markers)


def test_boundaries_off_the_row_edges_run_eagerly(decoder):
    shifted = torch.tensor([0, SEQ - 4, 2 * SEQ], dtype=torch.int32)
    assert "padded or packed" in _refusal(decoder, _ids(2), cu_seq_lens_k=shifted)


@pytest.mark.parametrize(
    "keyword", [{"cache": object()}, {"use_cache": True}, {"output_attentions": True}, {"token_type_ids": None}]
)
def test_a_keyword_the_capture_did_not_see_runs_eagerly(decoder, keyword):
    assert "the step passes" in _refusal(decoder, _ids(), **keyword)


def test_a_step_above_the_launch_bound_bound_runs_eagerly(decoder):
    assert "exceed the launch-bound bound" in _refusal(decoder, _ids(5))


def test_a_step_of_another_shape_than_the_capture_runs_eagerly(decoder):
    assert _refusal(decoder, _ids(2)) is None
    decoder._shape = graphed_module._Shape(1, SEQ)
    assert "differ from the captured" in _refusal(decoder, _ids(2))
    assert _refusal(decoder, _ids(1)) is None


def test_an_eval_or_no_grad_step_runs_eagerly(decoder):
    with torch.no_grad():
        assert _refusal(decoder, _ids()) == "not a training step"
    decoder.backbone.eval()
    assert _refusal(decoder, _ids()) == "not a training step"


def test_remove_restores_the_original_forward():
    backbone = _tiny_qwen3()
    graph = GraphedDecoder(backbone)
    assert backbone.forward == graph._forward
    graph.remove()
    assert "forward" not in vars(backbone) or backbone.forward == graph.original


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda m: setattr(m.config, "attention_dropout", 0.1), "attention dropout"),
        (lambda m: setattr(m.layers[1], "gradient_checkpointing", True), "gradient checkpointing"),
        (lambda m: m.layers[0].mlp.register_forward_hook(lambda *_: None), "layers.0.mlp"),
        (lambda m: setattr(m.config, "layer_types", ["full_attention", "sliding_attention"]), "sliding window"),
    ],
    ids=["dropout", "checkpointing", "hook", "sliding"],
)
def test_a_backbone_the_graph_would_serve_wrongly_is_refused(change, reason):
    backbone = _tiny_qwen3()
    assert graph_refusal(backbone) is None
    change(backbone)
    assert reason in graph_refusal(backbone)


def test_the_switch_turns_the_graph_off(monkeypatch):
    monkeypatch.setattr(graphed_callback, "_on_cuda", lambda backbone: True)
    args = SimpleNamespace(world_size=1, gradient_accumulation_steps=1, torch_compile=False)
    assert graphed_callback._run_refusal(args, _tiny_qwen3()) is None
    monkeypatch.setenv("HALO_DECODER_GRAPH", "0")
    assert graphed_callback._run_refusal(args, _tiny_qwen3()) == "HALO_DECODER_GRAPH=0"


@pytest.mark.parametrize(
    ("args", "config", "reason"),
    [
        (SimpleNamespace(world_size=2, gradient_accumulation_steps=1, torch_compile=False), None, "more than one"),
        (SimpleNamespace(world_size=1, gradient_accumulation_steps=2, torch_compile=False), None, "accumulation"),
        (SimpleNamespace(world_size=1, gradient_accumulation_steps=1, torch_compile=True), None, "torch.compile"),
        (
            SimpleNamespace(world_size=1, gradient_accumulation_steps=1, torch_compile=False),
            Qwen3MoeConfig(num_experts=4, num_experts_per_tok=2),
            "routed experts",
        ),
    ],
    ids=["multi-device", "accumulation", "compiled", "moe"],
)
def test_the_callback_leaves_a_run_it_cannot_serve_eager(monkeypatch, args, config, reason):
    monkeypatch.setattr(graphed_callback, "_on_cuda", lambda backbone: True)
    backbone = _tiny_qwen3()
    if config is not None:
        backbone.config = config
    assert reason in graphed_callback._run_refusal(args, backbone)
    assert "forward" not in vars(backbone)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

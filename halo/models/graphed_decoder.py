"""Replays a dense decoder's layer stack as one CUDA graph per direction where a training step is launch-bound.

At a few thousand tokens a dense step's kernels finish faster than the host can issue them: Qwen3-4B launches over a
thousand kernels a step across its 36 layers, and the GPU idles between them. A captured graph issues the whole stack's
forward, and its backward, as one launch each. The token embedding, the head and the loss stay eager, so the graph's
only input is the embedded batch and its only output is the normed last hidden state.

The graph is captured at the first step that qualifies and replayed while a step matches it: same row shape, rows that
are each one whole causal sequence (no padding, positions counting from zero), and no keyword the capture did not see.
Any other step runs the original forward, so a run that never qualifies is unchanged."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPast

logger = logging.getLogger(__name__)

# Tokens per micro-batch up to which a step is launch-bound on a Hopper-class GPU for a 4B dense model; above it the
# kernels outlast their launches, so a graph saves nothing and holds its activations between steps.
GRAPHED_DECODER_MAX_TOKENS = 8192

# Keywords the causal-LM wrapper hands its backbone that leave the decoder's math unchanged at these values.
_INERT_KWARGS: dict[str, object] = {
    "use_cache": (None, False),
    "cache": (None,),
    "inputs_embeds": (None,),
    "output_attentions": (None, False),
    "output_hidden_states": (None, False),
    "return_dict": (None, True),
    "cache_position": (None,),
}


# Keywords the causal-LM wrapper forwards for its loss, which no decoder layer reads.
_LOSS_KWARGS = frozenset({"num_items_in_batch"})
# Varlen boundaries a padding-free collator hands the attention; whole rows make them the dense causal layout.
_ROW_BOUNDARY_KWARGS = ("cu_seq_lens_q", "cu_seq_lens_k")
_ROW_LENGTH_KWARGS = ("max_length_q", "max_length_k")


@dataclass(frozen=True)
class _Shape:
    batch: int
    seq: int


class _LayerStack(nn.Module):
    """The decoder layers and the final norm, called with no mask and no position ids: each row is one causal
    sequence, so the attention runs its dense causal path and the rotary table comes from ``positions``."""

    def __init__(self, backbone: nn.Module, positions: torch.Tensor):
        super().__init__()
        self.layers = backbone.layers
        self.norm = backbone.norm
        self.rotary_emb = backbone.rotary_emb
        self.register_buffer("positions", positions, persistent=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        position_embeddings = self.rotary_emb(hidden_states, self.positions)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, attention_mask=None, position_ids=None, position_embeddings=position_embeddings
            )
            if isinstance(hidden_states, tuple):
                hidden_states = hidden_states[0]
        return self.norm(hidden_states)


def graph_refusal(backbone: nn.Module) -> str | None:
    """Why ``backbone`` cannot be graphed at all, or None. Checked once, before the first step."""
    config = backbone.config
    if set(getattr(config, "layer_types", None) or ["full_attention"]) != {"full_attention"}:
        return "a layer attends through a sliding window"
    if getattr(config, "attention_dropout", 0.0):
        return "attention dropout draws random numbers each step"
    if any(getattr(layer, "gradient_checkpointing", False) for layer in backbone.layers):
        return "gradient checkpointing recomputes the layers in the backward"
    hooked = [
        name
        for name, module in backbone.named_modules()
        if module._forward_hooks or module._forward_pre_hooks or module._backward_hooks
    ]
    if hooked:
        return f"module hooks would run only at capture ({hooked[0]})"
    if any(type(p) is not nn.Parameter for p in backbone.parameters()):
        return "a parameter is a tensor subclass"
    return None


class GraphedDecoder:
    """Owns the capture for one backbone and the forward that replays it; ``remove`` restores the original."""

    def __init__(self, backbone: nn.Module, *, max_tokens: int = GRAPHED_DECODER_MAX_TOKENS):
        self.backbone = backbone
        self.max_tokens = max_tokens
        self.original = backbone.forward
        self._graphed: Callable[[torch.Tensor], torch.Tensor] | None = None
        self._shape: _Shape | None = None
        self._refused: str | None = None
        self._logged: set[str] = set()
        backbone.forward = self._forward

    def remove(self) -> None:
        self.backbone.forward = self.original
        self._graphed = None

    @property
    def captured(self) -> bool:
        return self._graphed is not None

    def _step_refusal(self, input_ids, attention_mask, position_ids, kwargs) -> str | None:
        if not self.backbone.training or not torch.is_grad_enabled():
            return "not a training step"
        for key, value in kwargs.items():
            if key in _LOSS_KWARGS or key in _ROW_BOUNDARY_KWARGS or key in _ROW_LENGTH_KWARGS:
                continue
            if key not in _INERT_KWARGS or not any(value is allowed for allowed in _INERT_KWARGS[key]):
                return f"the step passes {key}"
        if input_ids is None or input_ids.dim() != 2:
            return "the step passes no 2-D input_ids"
        shape = _Shape(*input_ids.shape)
        if self._shape is None and shape.batch * shape.seq > self.max_tokens:
            return f"{shape.batch * shape.seq} tokens a step exceed the launch-bound bound {self.max_tokens}"
        if self._shape is not None and shape != self._shape:
            return f"rows of {shape} differ from the captured {self._shape}"
        if isinstance(attention_mask, dict):
            return "the step passes a prepared mask mapping"
        for key in _ROW_LENGTH_KWARGS:
            if key in kwargs and kwargs[key] != shape.seq:
                return f"{key} {kwargs[key]} is not the row length {shape.seq}"
        whole = None
        for key in _ROW_BOUNDARY_KWARGS:
            bounds = kwargs.get(key)
            if bounds is None:
                continue
            if bounds.numel() != shape.batch + 1:
                return f"{key} holds {bounds.numel() - 1} documents for {shape.batch} rows"
            rows = torch.arange(shape.batch + 1, device=bounds.device, dtype=bounds.dtype) * shape.seq
            at_rows = (bounds == rows).all()
            whole = at_rows if whole is None else whole & at_rows
        if attention_mask is not None:
            unpadded = attention_mask.bool().all()
            whole = unpadded if whole is None else whole & unpadded
        if position_ids is not None:
            counting = torch.arange(shape.seq, device=position_ids.device)
            in_order = (position_ids == counting).all()
            whole = in_order if whole is None else whole & in_order
        # One host read a step: a row with padding or a packed document must not take the graph's dense causal path.
        if whole is not None and not bool(whole):
            return "a row is padded or packed"
        return None

    def _forward(self, input_ids=None, attention_mask=None, position_ids=None, **kwargs):
        if self._refused is not None:
            return self.original(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, **kwargs
            )
        reason = self._step_refusal(input_ids, attention_mask, position_ids, kwargs)
        if reason is not None:
            if self.backbone.training and reason not in self._logged:
                self._logged.add(reason)
                logger.info("Decoder step runs eagerly: %s.", reason)
            if self._graphed is not None:
                self._release(reason)
            return self.original(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, **kwargs
            )
        hidden_states = self.backbone.embed_tokens(input_ids)
        if self._graphed is None:
            self._capture(hidden_states, _Shape(*input_ids.shape))
            if self._graphed is None:
                return self.original(
                    input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, **kwargs
                )
        return BaseModelOutputWithPast(last_hidden_state=self._graphed(hidden_states))

    def _capture(self, sample: torch.Tensor, shape: _Shape) -> None:
        positions = torch.arange(shape.seq, device=sample.device).unsqueeze(0).expand(shape.batch, -1)
        stack = _LayerStack(self.backbone, positions)
        static_input = sample.detach().clone().requires_grad_(sample.requires_grad)
        autocast = torch.is_autocast_enabled("cuda")
        dtype = torch.get_autocast_dtype("cuda")
        try:
            with torch.autocast("cuda", dtype=dtype, enabled=autocast, cache_enabled=False):
                self._graphed = torch.cuda.make_graphed_callables(stack, (static_input,), num_warmup_iters=2)
        except torch.OutOfMemoryError:
            self._graphed = None
            torch.cuda.empty_cache()
            self._refused = f"capturing {shape.batch} rows of {shape.seq} tokens ran out of memory"
            logger.warning("Decoder graph off: %s; every step runs eagerly.", self._refused)
            return
        self._shape = shape
        logger.info(
            "Captured the decoder's %d layers for %d rows of %d tokens as one CUDA graph a direction.",
            len(stack.layers),
            shape.batch,
            shape.seq,
        )

    def _release(self, reason: str) -> None:
        """A step the graph cannot serve frees it for good: a run whose shapes vary would otherwise hold a second
        copy of the layer activations."""
        self._graphed = None
        self._refused = reason
        torch.cuda.empty_cache()
        logger.warning("Decoder graph released: %s; every later step runs eagerly.", reason)

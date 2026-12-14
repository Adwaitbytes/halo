"""Installs the decoder CUDA graph (``halo/models/graphed_decoder.py``) on a single-device dense run and removes it at
the end of training."""

from __future__ import annotations

import logging

from transformers import TrainerCallback

from halo.env import env_flag
from halo.models.graphed_decoder import GraphedDecoder, graph_refusal
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.config_fields import has_routed_experts

logger = logging.getLogger(__name__)

_BACKBONE_PARTS = ("embed_tokens", "layers", "norm", "rotary_emb")


def _on_cuda(backbone) -> bool:
    return backbone.embed_tokens.weight.device.type == "cuda"


def _run_refusal(args, backbone) -> str | None:
    if not env_flag("HALO_DECODER_GRAPH", True):
        return "HALO_DECODER_GRAPH=0"
    if args.world_size != 1:
        return "the run spans more than one device"
    if args.gradient_accumulation_steps != 1:
        # A replay rewrites the gradient buffers the previous micro-batch's .grad aliases.
        return "gradient accumulation sums micro-batches into the graph's own gradient buffers"
    if args.torch_compile:
        return "torch.compile owns the forward"
    if backbone is None or not all(hasattr(backbone, part) for part in _BACKBONE_PARTS):
        return "the model has no embed/layers/norm/rotary decoder backbone"
    if not _on_cuda(backbone):
        return "the backbone is not on a CUDA device"
    if has_routed_experts(backbone.config):
        return "routed experts size their kernels from each step's routing"
    return graph_refusal(backbone)


class GraphedDecoderCallback(TrainerCallback):
    """Replays the decoder's layer stack from a CUDA graph on the steps that qualify; refuses the run, eager and
    unchanged, where any step could not."""

    def __init__(self):
        self._graph: GraphedDecoder | None = None

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        backbone = getattr(base_transformers_model(model), "model", None)
        reason = _run_refusal(args, backbone)
        if reason is not None:
            logger.info("Decoder CUDA graph off: %s.", reason)
            return
        self._graph = GraphedDecoder(backbone)

    def on_train_end(self, args, state, control, **kwargs):
        if self._graph is not None:
            self._graph.remove()
            self._graph = None

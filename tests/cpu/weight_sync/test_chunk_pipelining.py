#!/usr/bin/env python
"""Past the first chunk, the engine's answer to a chunk is awaited only before the next declare, so the trainer buffers
the next chunk while the engine loads the last one. The first chunk is confirmed at once: a failure there leaves the
sync replayable, and the replay re-sends the buffer, which must still hold that chunk."""

from __future__ import annotations

import pytest
import torch

from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from tests.common.weight_sync import offline_client, push

_BUDGET = 4096
# Two per chunk under the budget.
_PARAM_ELEMENTS = 384


class _RecordingEngine:
    """Records the order of buffering, declares and confirmations; ``fail_confirm`` makes that chunk's answer fail."""

    def __init__(self, client: VLLMWeightSyncClient, fail_confirm: int | None = None):
        self.events: list[tuple[str, object]] = []
        self.paused = False
        self._fail_confirm = fail_confirm
        buffer_param = client.buffer_param

        def record_buffer(name: str, snapshot: torch.Tensor) -> None:
            self.events.append(("buffer", name))
            buffer_param(name, snapshot)

        client.buffer_param = record_buffer
        client._start_engine_update = self._open
        client._dispatch_chunk = self._dispatch
        client._finish_engine_update = lambda tail: self._finish(client, tail)
        client._lift_pause = lambda timeout, context: self._resume()

    def _open(self) -> None:
        self.paused = True

    def _resume(self) -> None:
        self.paused = False

    def _dispatch(self, chunk, final: bool):
        index = sum(1 for kind, _ in self.events if kind == "declare")
        self.events.append(("declare", index))

        def confirm() -> None:
            self.events.append(("confirm", index))
            if index == self._fail_confirm:
                raise ConnectionError(f"engine failed chunk {index}")

        return confirm

    def _finish(self, client: VLLMWeightSyncClient, tail) -> None:
        self.events.append(("close", None))
        client._transmit_chunk(tail, final=True)
        self.events.append(("closed", None))

    def at(self, event: tuple[str, object]) -> int:
        return self.events.index(event)


def _params(count: int) -> list[tuple[str, torch.Tensor]]:
    return [(f"w{index}", torch.zeros(_PARAM_ELEMENTS, dtype=torch.float32)) for index in range(count)]


@pytest.fixture
def client(monkeypatch) -> VLLMWeightSyncClient:
    monkeypatch.setattr("halo.weight_sync.clients.base.WEIGHT_SYNC_CHUNK_BYTES", _BUDGET)
    return offline_client(VLLMWeightSyncClient)


def test_a_later_chunk_is_confirmed_only_after_the_next_chunk_is_buffered(client):
    engine = _RecordingEngine(client)

    push(client, _params(8))

    declares = [index for kind, index in engine.events if kind == "declare"]
    assert declares == [0, 1, 2, 3], f"8 params at 2 per chunk make 4 declares, got {engine.events}"
    assert engine.at(("confirm", 0)) == engine.at(("declare", 0)) + 1, (
        f"the first chunk must be confirmed before anything else is buffered: {engine.events}"
    )
    for index in (1, 2):
        next_first = f"w{2 * (index + 1)}"
        assert engine.at(("buffer", next_first)) < engine.at(("confirm", index)) < engine.at(("declare", index + 1)), (
            f"chunk {index} must be confirmed after {next_first} is buffered and before chunk {index + 1} is "
            f"declared: {engine.events}"
        )
    assert engine.at(("confirm", 3)) < engine.at(("closed", None)), (
        f"the tail is confirmed before the close: {engine.events}"
    )
    assert client._chunks_sent == 0 and client._in_flight is None and not engine.paused


def test_a_failed_later_chunk_raises_at_the_next_declare_and_leaves_the_engine_paused(client):
    engine = _RecordingEngine(client, fail_confirm=1)

    with pytest.raises(ConnectionError, match="engine failed chunk 1"):
        push(client, _params(8))

    assert ("declare", 2) not in engine.events, f"no chunk may be declared past a failed one: {engine.events}"
    assert not client.can_replay_sync, "chunk 0 landed, so the engine holds part of the new weights"
    assert engine.paused, "an engine holding neither policy must stay paused"
    with pytest.raises(RuntimeError, match="RESTART"):
        push(client, _params(2))


def test_a_chunk_failed_before_the_tail_raises_before_the_close(client):
    """A failure of the chunk before the tail is a mid-stream one: the close would end the engine's update session and
    finalize a reload that holds part old, part new weights."""
    engine = _RecordingEngine(client, fail_confirm=1)

    with pytest.raises(ConnectionError, match="engine failed chunk 1"):
        push(client, _params(6))

    assert ("close", None) not in engine.events, f"the close ran past a failed chunk: {engine.events}"
    assert engine.paused and not client.can_replay_sync


def test_a_failed_first_chunk_keeps_its_params_buffered_for_the_replay(client):
    engine = _RecordingEngine(client, fail_confirm=0)
    params = _params(3)

    with pytest.raises(ConnectionError, match="engine failed chunk 0"):
        for name, tensor in params:
            client.update_named_param(name, tensor)

    assert client.can_replay_sync, "nothing landed, so the pool may reconnect and replay"
    assert [name for name, _ in client.drain_param_buffer()] == ["w0", "w1"], (
        f"the replay re-sends the buffer, which must still hold the failed first chunk: {engine.events}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

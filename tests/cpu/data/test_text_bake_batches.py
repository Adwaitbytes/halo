"""The raw-text bake tokenizes a map batch in one call: the same ids as the row processor, document for document, with
empty documents dropped in the map and no mask on a packed bake."""

import copy

import pytest
from datasets import Dataset

from halo.data.pipeline.text_rows import build_text_batch_processor, build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from tests.common.models import GEMMA4_26B_A4B, QWEN3_5_9B
from tests.common.tokenizers import load_cached_tokenizer

# Metaspace BPE (Gemma 4) and byte-level BPE (Qwen3.5): the two tokenizer shapes the reference rows cover.
TOKENIZERS = [GEMMA4_26B_A4B, QWEN3_5_9B]
DOCUMENTS = [
    "The quick brown fox jumps over the lazy dog.",
    "",
    "  leading and trailing spaces  ",
    None,
    "日本語のテキストと émoji 🚀 and code:\n\tdef f(x):\n\t\treturn x * 2\n",
    "word " * 900,
    "<eos> written out as text, and <|im_end|> too",
    "a",
]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets-cache"))


def _row_ids(tokenizer, documents, *, truncate: bool, max_length: int = 64) -> list[list[int]]:
    process_row = build_text_row_processor(tokenizer, max_length, truncate=truncate)
    rows = [process_row({"text": document}) for document in documents]
    return [row["input_ids"] for row in rows if any(row["attention_mask"])]


@pytest.mark.parametrize("model", TOKENIZERS)
@pytest.mark.parametrize("truncate", [True, False], ids=["truncated", "whole"])
def test_a_batch_encodes_every_kept_document_as_the_row_processor_does(model, truncate):
    tokenizer = load_cached_tokenizer(model)
    process_batch = build_text_batch_processor(tokenizer, 64, truncate=truncate)

    batch = process_batch({"text": DOCUMENTS})

    assert batch["input_ids"] == _row_ids(tokenizer, DOCUMENTS, truncate=truncate)
    assert batch["attention_mask"] == [[1] * len(ids) for ids in batch["input_ids"]]


@pytest.mark.parametrize("model", TOKENIZERS)
def test_a_backend_carrying_its_own_truncation_keeps_whole_documents(model):
    """The Rust fast path would apply the backend's truncation, which ``__call__`` clears, so it is not taken."""
    tokenizer = copy.deepcopy(load_cached_tokenizer(model))
    tokenizer.backend_tokenizer.enable_truncation(max_length=3)

    batch = build_text_batch_processor(tokenizer, 64, truncate=False)({"text": DOCUMENTS})

    assert batch["input_ids"] == _row_ids(load_cached_tokenizer(model), DOCUMENTS, truncate=False)
    assert max(len(ids) for ids in batch["input_ids"]) > 3


def _config(model: str, *, pack: bool) -> PreprocessingConfig:
    return PreprocessingConfig(
        model_name_or_path=model,
        mode="text",
        max_length=64,
        pack_sequences=pack,
        train_on_completions_only=False,
        num_proc=2,
    )


@pytest.mark.parametrize("model", TOKENIZERS)
def test_a_packed_text_bake_keeps_only_the_ids_the_packer_reads(model):
    tokenizer = load_cached_tokenizer(model)

    tokenized = tokenize_dataset(Dataset.from_dict({"text": DOCUMENTS}), tokenizer, _config(model, pack=True))

    assert tokenized.column_names == ["input_ids"]
    assert tokenized["input_ids"] == _row_ids(tokenizer, DOCUMENTS, truncate=False)


@pytest.mark.parametrize("model", TOKENIZERS)
def test_an_unpacked_text_bake_keeps_truncated_ids_and_their_mask(model):
    tokenizer = load_cached_tokenizer(model)

    tokenized = tokenize_dataset(Dataset.from_dict({"text": DOCUMENTS}), tokenizer, _config(model, pack=False))

    assert tokenized["input_ids"] == _row_ids(tokenizer, DOCUMENTS, truncate=True)
    assert tokenized["attention_mask"] == [[1] * len(ids) for ids in tokenized["input_ids"]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

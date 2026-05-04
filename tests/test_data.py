"""CPU tests for sequence packing + packed-batch collation.

Tests in this file are deliberately pure-Python: they exercise the packer's
boundary logic and the collator's offset arithmetic without ever loading a HF
dataset or constructing a model. Streaming-side integration is covered by
test_pretrain_smoke.py.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from data import (
    IGNORE_INDEX,
    PackedSeqCollator,
    PackedTextDataset,
    _load_component,
    _resolve_component_files,
    pack_tokenized_documents,
)


# ---------------------------------------------------------------------------
# pack_tokenized_documents
# ---------------------------------------------------------------------------

EOS = 0


def test_packs_multiple_short_docs_into_one_row() -> None:
    rows = list(pack_tokenized_documents([[10, 11], [20, 21, 22], [30, 31]], 5, EOS))

    # buffer = [10, 11, EOS, 20, 21, 22, EOS, 30, 31, EOS] -> 10 tokens -> 2 rows
    assert len(rows) == 2

    # Row 0 = [10, 11, EOS, 20, 21]; segments are the 3-token doc-A and the
    # first 2 tokens of doc-B; the third doc-B token spills to row 1.
    assert rows[0]["input_ids"] == [10, 11, EOS, 20, 21]
    assert rows[0]["doc_lens"] == [3, 2]
    assert rows[0]["position_ids"] == [0, 1, 2, 0, 1]
    assert rows[0]["labels"] == [IGNORE_INDEX, 11, EOS, IGNORE_INDEX, 21]

    assert rows[1]["input_ids"] == [22, EOS, 30, 31, EOS]
    assert rows[1]["doc_lens"] == [2, 3]
    assert rows[1]["position_ids"] == [0, 1, 0, 1, 2]
    assert rows[1]["labels"] == [IGNORE_INDEX, EOS, IGNORE_INDEX, 31, EOS]


def test_doc_smaller_than_seq_len_does_not_emit() -> None:
    """A single doc shorter than seq_len stays buffered until more arrives."""
    rows = list(pack_tokenized_documents([[1, 2, 3]], seq_len=8, eos_token_id=EOS))
    assert rows == []


def test_long_doc_split_across_rows_resets_position_ids() -> None:
    """A doc longer than seq_len splits into multiple rows; each row's
    position_ids restart at 0 because cu_seqlens treats each row segment as a
    fresh attention sequence."""
    rows = list(pack_tokenized_documents([[1, 2, 3, 4, 5, 6, 7, 8], [90, 91]], 4, EOS))

    # Long doc + EOS = 9 tokens -> rows 0,1 fill from it, leaving 1 spill token.
    # Then short doc + EOS = 3 tokens -> row 2 = [spill, 90, 91, EOS].
    assert len(rows) == 3

    assert rows[0]["input_ids"] == [1, 2, 3, 4]
    assert rows[0]["doc_lens"] == [4]
    assert rows[0]["position_ids"] == [0, 1, 2, 3]

    assert rows[1]["input_ids"] == [5, 6, 7, 8]
    assert rows[1]["doc_lens"] == [4]
    assert rows[1]["position_ids"] == [0, 1, 2, 3]

    assert rows[2]["input_ids"] == [EOS, 90, 91, EOS]
    assert rows[2]["doc_lens"] == [1, 3]
    assert rows[2]["position_ids"] == [0, 0, 1, 2]
    assert rows[2]["labels"] == [IGNORE_INDEX, IGNORE_INDEX, 91, EOS]


def test_empty_docs_are_skipped() -> None:
    """Empty docs would emit `[EOS]` segments — degenerate; we drop them."""
    rows_with = list(pack_tokenized_documents([[1, 2], [], [3, 4]], 3, EOS))
    rows_without = list(pack_tokenized_documents([[1, 2], [3, 4]], 3, EOS))
    assert rows_with == rows_without


def test_packer_appends_eos_after_every_doc() -> None:
    """3 content tokens + EOS = 4 = seq_len -> emits one row ending in EOS."""
    rows = list(pack_tokenized_documents([[7, 8, 9]], seq_len=4, eos_token_id=EOS))
    assert len(rows) == 1
    assert rows[0]["input_ids"] == [7, 8, 9, EOS]
    assert rows[0]["doc_lens"] == [4]
    # And every emitted row ends in EOS as long as the row's tail segment is
    # the END of a doc (not a spilled long-doc continuation).
    rows = list(pack_tokenized_documents([[1, 2, 3], [4, 5, 6]], seq_len=4, eos_token_id=EOS))
    assert rows[0]["input_ids"][-1] == EOS  # end of first doc
    assert rows[1]["input_ids"][-1] == EOS  # end of second doc


def test_first_label_position_of_every_segment_is_masked() -> None:
    """Boundary mask invariant: for every segment, labels[seg_start] = IGNORE_INDEX."""
    rows = list(pack_tokenized_documents([[1, 2], [3], [4, 5, 6], [7]], 4, EOS))
    for row in rows:
        offset = 0
        for seg_len in row["doc_lens"]:
            assert row["labels"][offset] == IGNORE_INDEX, (
                f"row {row['input_ids']} doc_lens {row['doc_lens']}: "
                f"labels[{offset}] should be IGNORE_INDEX"
            )
            offset += seg_len


def test_doc_lens_always_sum_to_seq_len() -> None:
    rows = list(pack_tokenized_documents(
        [[i, i + 1, i + 2, i + 3, i + 4] for i in range(0, 100, 5)],
        seq_len=7,
        eos_token_id=EOS,
    ))
    assert rows
    for row in rows:
        assert sum(row["doc_lens"]) == len(row["input_ids"]) == 7


# ---------------------------------------------------------------------------
# PackedSeqCollator
# ---------------------------------------------------------------------------

def test_collator_stacks_tensors_with_correct_shapes_and_dtypes() -> None:
    rows = list(pack_tokenized_documents([[1, 2], [3, 4, 5], [6, 7]], 4, EOS))
    batch = PackedSeqCollator()(rows)

    assert batch["input_ids"].shape == (len(rows), 4)
    assert batch["input_ids"].dtype == torch.long
    assert batch["labels"].shape == (len(rows), 4)
    assert batch["labels"].dtype == torch.long
    assert batch["position_ids"].shape == (len(rows), 4)
    assert batch["position_ids"].dtype == torch.long
    # The collator does NOT emit cu_seqlens — the model derives it from
    # position_ids inside forward, because Accelerate's DataLoaderDispatcher
    # would slice a (num_seqs+1,) cu_seqlens tensor by [0:batch_size] and
    # silently truncate it.
    assert set(batch.keys()) == {"input_ids", "labels", "position_ids"}


def test_position_ids_encode_segment_boundaries() -> None:
    """`position_ids` is the only sequence-boundary signal we hand the model.
    Every independent attention sequence inside the batch must start at
    position 0 — that is what lets the model recover cu_seqlens from
    position_ids alone."""
    rows = list(pack_tokenized_documents([[10, 11], [20, 21, 22], [30, 31]], 5, EOS))
    batch = PackedSeqCollator()(rows)

    # Row 0 doc_lens=[3, 2] -> position_ids=[0,1,2, 0,1]
    # Row 1 doc_lens=[2, 3] -> position_ids=[0,1, 0,1,2]
    assert batch["position_ids"][0].tolist() == [0, 1, 2, 0, 1]
    assert batch["position_ids"][1].tolist() == [0, 1, 0, 1, 2]


def test_collator_rejects_inconsistent_doc_lens() -> None:
    """A row whose doc_lens don't sum to len(input_ids) means the producer is
    broken. Fail loudly rather than emit a malformed cu_seqlens that FA2 would
    silently mis-partition."""
    bad_row = {
        "input_ids": [1, 2, 3, 4],
        "labels": [IGNORE_INDEX, 2, 3, 4],
        "position_ids": [0, 1, 2, 3],
        "doc_lens": [2, 1],  # sums to 3, not 4
    }
    try:
        PackedSeqCollator()([bad_row])
    except ValueError as e:
        assert "doc_lens sum to 3" in str(e)
    else:
        raise AssertionError("collator should have rejected mismatched doc_lens")


# ---------------------------------------------------------------------------
# PackedTextDataset (in-memory source, no HF datasets / network)
# ---------------------------------------------------------------------------

class _ToyTokenizer:
    """Whitespace tokenizer with EOS token id 0."""
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        # Token ids start at 1 so we can distinguish content from EOS.
        return {"input_ids": [int(t) + 1 for t in text.split()]}


class _ToyTextSource:
    """Iterable yielding {"text": ...} dicts; no HF, no streaming, no shuffling."""
    def __init__(self, texts):
        self._texts = texts

    def __iter__(self):
        for t in self._texts:
            yield {"text": t}


def test_packed_text_dataset_end_to_end_packs_streamed_text() -> None:
    source = _ToyTextSource(["1 2 3 4", "5 6", "7 8 9 10 11"])
    ds = PackedTextDataset(source=source, tokenizer=_ToyTokenizer(),
                           seq_len=6, eos_token_id=0)
    rows = list(ds)

    # Tokenized: [2,3,4,5], [6,7], [8,9,10,11,12]. After +EOS each:
    # [2,3,4,5,EOS] (5) + [6,7,EOS] (3) + [8,9,10,11,12,EOS] (6) = 14 tokens.
    # seq_len=6 -> rows 0, 1 fill (12 tokens), 2 spill remain.
    assert len(rows) == 2
    assert rows[0]["input_ids"] == [2, 3, 4, 5, EOS, 6]
    assert rows[0]["doc_lens"] == [5, 1]
    assert rows[0]["position_ids"] == [0, 1, 2, 3, 4, 0]
    assert rows[1]["input_ids"] == [7, EOS, 8, 9, 10, 11]
    assert rows[1]["doc_lens"] == [2, 4]


# ---------------------------------------------------------------------------
# _load_component file_skip — the file-level offset that lets Stage 2 consume
# parquet shards Stage 1 hasn't touched. We slice at the data_files= list
# instead of using IterableDataset.skip() because the latter has a boundary
# bug on streaming parquet.
# ---------------------------------------------------------------------------

PYTHON_EDU_BAKE_DIR = Path("./datasets/python-edu")
PYTHON_EDU_GLOB = str(PYTHON_EDU_BAKE_DIR / "shard-*.parquet")

needs_local_bake = pytest.mark.skipif(
    not PYTHON_EDU_BAKE_DIR.exists() or not list(PYTHON_EDU_BAKE_DIR.glob("shard-*.parquet")),
    reason=f"requires the python-edu local bake at {PYTHON_EDU_BAKE_DIR}",
)


@needs_local_bake
def test_resolve_component_files_local_glob_sorted() -> None:
    """Local-glob resolution returns the parquet files in shard-name order."""
    files = _resolve_component_files({"path": PYTHON_EDU_GLOB})
    assert files == sorted(files), "files must be sorted for deterministic order"
    assert all(f.endswith(".parquet") for f in files)
    assert files[0].endswith("shard-00000.parquet")


@needs_local_bake
def test_resolve_component_files_file_skip_drops_prefix() -> None:
    """`file_skip: K` drops exactly the first K files from the resolved list."""
    full = _resolve_component_files({"path": PYTHON_EDU_GLOB})
    skipped_3 = _resolve_component_files({"path": PYTHON_EDU_GLOB, "file_skip": 3})
    assert skipped_3 == full[3:]
    assert len(skipped_3) == len(full) - 3


@needs_local_bake
def test_resolve_component_files_file_skip_past_end_raises() -> None:
    """Skipping past the end is a fail-loud error, not a silent empty stream."""
    full = _resolve_component_files({"path": PYTHON_EDU_GLOB})
    with pytest.raises(ValueError, match="file_skip="):
        _resolve_component_files({"path": PYTHON_EDU_GLOB, "file_skip": len(full)})


@needs_local_bake
def test_resolve_component_files_negative_file_skip_raises() -> None:
    with pytest.raises(ValueError, match="file_skip must be >= 0"):
        _resolve_component_files({"path": PYTHON_EDU_GLOB, "file_skip": -1})


@needs_local_bake
def test_resolve_component_files_empty_glob_raises() -> None:
    with pytest.raises(ValueError, match="matched no files"):
        _resolve_component_files({"path": "/tmp/nonexistent-glob-*.parquet"})


def _first_n_texts(ds, n: int) -> list[str]:
    out = []
    for ex in ds:
        out.append(ex["text"])
        if len(out) == n:
            break
    return out


@needs_local_bake
def test_load_component_file_skip_yields_disjoint_rows() -> None:
    """`file_skip: K` yields rows starting at file K — no overlap with [0:K].

    Each pre-baked python-edu shard holds 50K rows. Sampling the first 5 rows
    of `file_skip: 0` and `file_skip: 1` must produce disjoint texts, since
    they come from different parquet files. This is the property Stage 2
    relies on: by setting `file_skip` past Stage 1's per-component file
    consumption, Stage 2 sees rows Stage 1 never touched.
    """
    ds_full = _load_component({"path": PYTHON_EDU_GLOB})
    ds_skip1 = _load_component({"path": PYTHON_EDU_GLOB, "file_skip": 1})
    ds_skip5 = _load_component({"path": PYTHON_EDU_GLOB, "file_skip": 5})

    texts_full = _first_n_texts(ds_full, 5)
    texts_skip1 = _first_n_texts(ds_skip1, 5)
    texts_skip5 = _first_n_texts(ds_skip5, 5)

    assert len(texts_full) == 5
    assert len(texts_skip1) == 5
    assert len(texts_skip5) == 5

    # Disjoint: every (full vs skipped) pair has zero overlap among the
    # first 5 rows. Each shard has 50K rows, so the first row of shard 1
    # is at global offset 50,000 — far from the first 5 rows of shard 0.
    assert not (set(texts_full) & set(texts_skip1)), \
        "file_skip=1 leaked rows from file 0"
    assert not (set(texts_full) & set(texts_skip5)), \
        "file_skip=5 leaked rows from file 0"
    assert not (set(texts_skip1) & set(texts_skip5)), \
        "file_skip=1 and file_skip=5 should start at different files"


@needs_local_bake
def test_load_component_file_skip_first_row_matches_target_shard() -> None:
    """`file_skip: K` first row equals shard K's row 0 (read directly via pyarrow)."""
    import pyarrow.parquet as pq

    shards = sorted(PYTHON_EDU_BAKE_DIR.glob("shard-*.parquet"))
    for k in (0, 1, 5, 10):
        if k >= len(shards):
            continue
        expected_first = pq.read_table(shards[k])["text"][0].as_py()

        component = {"path": PYTHON_EDU_GLOB} if k == 0 else \
                    {"path": PYTHON_EDU_GLOB, "file_skip": k}
        ds = _load_component(component)
        actual_first = next(iter(ds))["text"]

        assert actual_first == expected_first, \
            f"file_skip={k}: first row mismatch (shard {k} row 0 expected)"


needs_hub = pytest.mark.skipif(
    os.environ.get("HF_HUB_OFFLINE") == "1",
    reason="requires HF Hub network access (set HF_HUB_OFFLINE=0 or unset to enable)",
)


@needs_hub
def test_resolve_component_files_hf_hub_smollm_corpus() -> None:
    """Hub resolution returns the right number of parquet files in sorted order.

    `HuggingFaceTB/smollm-corpus` ships fineweb-edu-dedup as 234 sharded
    parquet files. The names follow `train-NNNNN-of-00234.parquet`, so
    lexicographic sort matches numeric order.
    """
    files = _resolve_component_files({
        "name": "HuggingFaceTB/smollm-corpus",
        "config": "fineweb-edu-dedup",
    })
    assert len(files) == 234
    assert files == sorted(files)
    assert files[0].endswith("train-00000-of-00234.parquet")
    assert files[-1].endswith("train-00233-of-00234.parquet")
    assert all(f.startswith("hf://datasets/HuggingFaceTB/smollm-corpus/") for f in files)


@needs_hub
def test_resolve_component_files_hf_hub_with_file_skip() -> None:
    """`file_skip: K` on a Hub component drops the first K resolved files."""
    full = _resolve_component_files({
        "name": "HuggingFaceTB/smollm-corpus",
        "config": "cosmopedia-v2",
    })
    skipped = _resolve_component_files({
        "name": "HuggingFaceTB/smollm-corpus",
        "config": "cosmopedia-v2",
        "file_skip": 100,
    })
    assert skipped == full[100:]
    assert len(skipped) == len(full) - 100

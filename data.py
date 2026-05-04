"""Pretraining data pipeline: stream, tokenize, pack, and build cu_seqlens.

Two public entry points:

    build_dataset(components, seq_len, tokenizer_name, seed, ...)
        Returns a torch IterableDataset that streams a HF interleaved mixture,
        tokenizes on the fly, and packs documents into fixed-length rows
        separated by EOS. Each emitted row carries `doc_lens` so the collator
        can build batch-global `cu_seqlens`.

    PackedSeqCollator()
        Stacks rows into (B, T) tensors. The model derives `cu_seqlens`
        from `position_ids` inside its forward (see `nsa.modeling.model.
        _derive_cu_seqlens`) — we deliberately do NOT emit a `cu_seqlens`
        tensor from the collator, because Accelerate's `DataLoaderDispatcher`
        slices every batch tensor by `[0:per_device_batch_size]` and would
        silently truncate any tensor whose first dim isn't `batch_size`.
        `position_ids` has shape `(B, T)` and survives the slice unchanged.

Why packing matters: at 4k context, most documents are << 4k. Without packing,
80%+ of every batch would be PAD tokens. With EOS-separated packing + the
model-side cu_seqlens derivation masking out cross-document attention, every
token in the batch contributes to the loss.

Why not `transformers.DataCollatorWithFlattening`: HF ships a packing collator
but it flattens the entire mini-batch into a single `(1, total_T)` row of
variable size. We deliberately use `(B, T)` fixed-length packed rows so
`tokens_per_step = B * T * grad_accum` is a constant — needed for a clean
total-tokens-vs-cosine-LR-schedule plan. Both conventions are valid; the
trade-off is fixed-shape steps vs no padding inside a row.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from typing import Any

import torch
from torch.utils.data import IterableDataset


IGNORE_INDEX = -100


# ----------------------------------------------------------------------------
# Pure-Python packer (CPU-testable, no HF dependency)
# ----------------------------------------------------------------------------

def _slice_row(pending: list[list[int]], seq_len: int) -> tuple[list[int], list[int]]:
    """Pull `seq_len` tokens off the front of `pending`, mutating it in place.

    Returns the row tokens and the segment-by-segment lengths that make up the
    row. A long doc that runs past `seq_len` is split: the first `seq_len`
    tokens form one segment of this row, the remainder stays in `pending` as
    the leading segment of the next row.
    """
    row: list[int] = []
    doc_lens: list[int] = []
    while len(row) < seq_len:
        seg = pending[0]
        take = min(len(seg), seq_len - len(row))
        row.extend(seg[:take])
        doc_lens.append(take)
        if take == len(seg):
            pending.pop(0)
        else:
            pending[0] = seg[take:]
    return row, doc_lens


def _make_example(row: list[int], doc_lens: list[int]) -> dict[str, list[int]]:
    """Compose the (input_ids, labels, position_ids, doc_lens) for one row.

    Boundary masking: the first label position of each segment is set to
    IGNORE_INDEX. Combined with HF's left-shift inside the loss function,
    this masks the prediction immediately after each EOS — i.e. the model is
    not asked to predict the first token of doc B from the trailing context
    of doc A. (For the very first segment in a row this is technically
    redundant since the shift drops `labels[0]` anyway, but a uniform rule is
    easier to reason about.)

    `position_ids` reset to 0 at each segment boundary so RoPE encodes
    relative positions within each independent attention sequence — matching
    what `cu_seqlens` will tell FlashAttention. A long doc split across rows
    therefore presents each row segment to the model as a fresh sequence;
    this is the standard packing convention (Megatron, OLMo, GPT-NeoX).
    """
    labels = list(row)
    position_ids: list[int] = []
    offset = 0
    for seg_len in doc_lens:
        labels[offset] = IGNORE_INDEX
        position_ids.extend(range(seg_len))
        offset += seg_len
    return {
        "input_ids": row,
        "labels": labels,
        "position_ids": position_ids,
        "doc_lens": doc_lens,
    }


def pack_tokenized_documents(
    tokenized_docs: Iterable[Sequence[int]],
    seq_len: int,
    eos_token_id: int,
) -> Iterator[dict[str, list[int]]]:
    """Pack EOS-separated tokenized docs into fixed-length rows."""
    pending: list[list[int]] = []
    pending_total = 0

    for doc in tokenized_docs:
        if not doc:
            # Skip empty documents — emitting `[EOS]` segments adds noise
            # without supplying any prediction signal.
            continue
        segment = list(doc) + [eos_token_id]
        pending.append(segment)
        pending_total += len(segment)

        while pending_total >= seq_len:
            row, doc_lens = _slice_row(pending, seq_len)
            pending_total -= seq_len
            yield _make_example(row, doc_lens)


# ----------------------------------------------------------------------------
# Streaming dataset: HF mixture -> packed rows
# ----------------------------------------------------------------------------

class PackedTextDataset(IterableDataset):
    """torch IterableDataset wrapper over a HF text source + tokenizer."""

    def __init__(
        self,
        source: Any,
        tokenizer: Any,
        seq_len: int,
        eos_token_id: int,
    ) -> None:
        super().__init__()
        self.source = source
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.eos_token_id = eos_token_id

    def set_epoch(self, epoch: int) -> None:
        # Forwarded so HF Trainer can reshuffle each epoch.
        if hasattr(self.source, "set_epoch"):
            self.source.set_epoch(epoch)

    def _stream_token_ids(self) -> Iterator[list[int]]:
        for example in self.source:
            yield self.tokenizer(example["text"], add_special_tokens=False)["input_ids"]

    def __iter__(self) -> Iterator[dict[str, list[int]]]:
        return pack_tokenized_documents(
            self._stream_token_ids(),
            seq_len=self.seq_len,
            eos_token_id=self.eos_token_id,
        )


_SOFTWAREHERITAGE_S3 = None


def _softwareheritage_s3_client() -> Any:
    """Anonymous S3 client for the public softwareheritage bucket.

    Lazy-constructed per process so each DataLoader worker gets its own
    (boto3 clients aren't fork-safe / pickle-friendly).
    """
    global _SOFTWAREHERITAGE_S3
    if _SOFTWAREHERITAGE_S3 is None:
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config
        _SOFTWAREHERITAGE_S3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    return _SOFTWAREHERITAGE_S3


def _fetch_softwareheritage_blob(example: dict[str, Any]) -> dict[str, str]:
    """Resolve a Software Heritage `blob_id` to text.

    Used for `HuggingFaceTB/smollm-corpus` `python-edu` (and other subsets
    sourced from The Stack v2): the dataset rows store blob_id references
    rather than the source text, with the actual contents living gzipped at
    `s3://softwareheritage/content/<blob_id>`. Anonymous S3 read + gzip
    decompression via direct `boto3.get_object` (smart_open's `Reader`
    init triggers an extra HEAD/GET per blob, doubling latency).

    Returns `{"text": ""}` for blobs that have been removed from the
    archive (`NoSuchKey`) — the packer drops empty docs, so these are
    silently filtered out of the training stream. Other S3 errors
    propagate.
    """
    import gzip
    from botocore.exceptions import ClientError

    blob_id = example["blob_id"]
    s3 = _softwareheritage_s3_client()
    try:
        resp = s3.get_object(Bucket="softwareheritage", Key=f"content/{blob_id}")
    except ClientError as exc:
        if exc.response["Error"]["Code"] == "NoSuchKey":
            return {"text": ""}
        raise
    return {"text": gzip.decompress(resp["Body"].read()).decode("utf-8", errors="ignore")}


def _resolve_hub_parquet_files(name: str, config: str | None) -> list[str]:
    """List the parquet shards on HF Hub for a `(name, config)` pair, sorted.

    Returns paths *relative to the repo root* (e.g.
    `fineweb-edu-dedup/train-00000-of-00234.parquet`). Caller prepends
    `hf://datasets/{name}/` to form `data_files` URLs for the parquet builder.
    Sorting matches the lexicographic order the HF Hub UI shows, which for
    the standard `train-NNNNN-of-MMMMM.parquet` convention is also the row
    order the canonical `load_dataset(name, config)` would consume.
    """
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(name, repo_type="dataset")
    prefix = f"{config}/" if config else ""
    matches = sorted(
        f for f in files
        if f.startswith(prefix) and f.endswith(".parquet")
    )
    if not matches:
        raise ValueError(
            f"no parquet files found on Hub for {name} (config={config!r}, "
            f"prefix={prefix!r})"
        )
    return matches


def _resolve_component_files(component: dict[str, Any]) -> list[str]:
    """Build the parquet `data_files` list for a component.

    For `path:` components, glob locally and sort. For `name:` components,
    list Hub files and prepend the `hf://datasets/{name}/` URL prefix. The
    optional `file_skip:` field drops the first K files of the resolved
    list — used by Stage 2 to consume parquet shards Stage 1 hasn't
    touched. HF Hub's parquet streaming is bug-prone for
    `IterableDataset.skip()` past a shard boundary, so we slice at the file
    list level instead — an explicit `data_files=[K:]` never opens
    files [0:K] at all.
    """
    import glob as _glob

    file_skip = int(component.get("file_skip", 0))
    if file_skip < 0:
        raise ValueError(f"file_skip must be >= 0, got {file_skip}")

    if (path := component.get("path")) is not None:
        files = sorted(_glob.glob(path))
        if not files:
            raise ValueError(f"path glob {path!r} matched no files")
    else:
        name = component["name"]
        rel_files = _resolve_hub_parquet_files(name, component.get("config"))
        files = [f"hf://datasets/{name}/{rel}" for rel in rel_files]

    if file_skip >= len(files):
        raise ValueError(
            f"file_skip={file_skip} >= total files={len(files)} for "
            f"component {component.get('name') or component.get('path')!r}"
        )
    return files[file_skip:]


def _load_component(component: dict[str, Any]) -> Any:
    """Load one dataset component, narrow to `text`, apply optional filter.

    Loading modes:

    1. `path:` set — local parquet glob, loaded via the parquet builder.
       Used for the pre-baked python-edu cache (see `tools/bake_python_edu.py`)
       so we don't pay per-example S3 latency during training.
    2. `name:` set, no `file_skip` — canonical `load_dataset(name, config, ...)`.
       Rows have either a `text` column (most subsets) or a `blob_id` column
       resolved via the Software Heritage S3 fallback (python-edu when not
       pre-baked).
    3. `name:` set with `file_skip:` — files are resolved on Hub via
       `huggingface_hub.HfApi`, sliced `[file_skip:]`, and loaded through the
       parquet builder with explicit `data_files=` URLs. This bypasses the
       canonical name/config dispatch *and* `IterableDataset.skip()` (which
       has a boundary bug on streaming parquet that yields the wrong shard).
    """
    from datasets import load_dataset

    name = component.get("name")
    config = component.get("config")
    path = component.get("path")
    file_skip = int(component.get("file_skip", 0))
    split = component.get("split", "train")
    streaming = component.get("streaming", True)

    use_explicit_files = path is not None or file_skip > 0
    if use_explicit_files:
        data_files = _resolve_component_files(component)
        ds = load_dataset("parquet", data_files=data_files, split=split, streaming=streaming)
    elif name is None:
        raise ValueError("dataset component must set either `name` or `path`")
    elif config is None:
        ds = load_dataset(name, split=split, streaming=streaming)
    else:
        ds = load_dataset(name, config, split=split, streaming=streaming)

    columns = ds.column_names or []
    if "text" not in columns:
        if "blob_id" not in columns:
            raise ValueError(
                f"dataset {name or path}/{config} has neither a `text` column "
                f"nor a `blob_id` column; columns={columns}"
            )
        ds = ds.map(_fetch_softwareheritage_blob, remove_columns=columns)

    # `select_columns` fails loudly if "text" is somehow absent — desired
    # behavior. After a blob_id fetch this is a no-op (only "text" remains).
    ds = ds.select_columns("text")

    min_chars = component.get("filter_min_chars")
    if min_chars is not None:
        ds = ds.filter(lambda ex, n=int(min_chars): len(ex["text"]) > n)

    return ds


def build_dataset(
    components: list[dict[str, Any]],
    seq_len: int,
    tokenizer: Any,
    seed: int,
    data_seed: int | None = None,
    shuffle_buffer: int = 10_000,
) -> PackedTextDataset:
    """Stream the configured mixture, tokenize, and pack into seq_len rows.

    `components` follows `pretrain_configs/stage*_*.yaml`'s `dataset.components`
    schema: each entry is `{name, config?, split?, probability, filter_min_chars?}`.
    `data_seed` controls interleave + shuffle order independently of `seed`
    (which is the model/optimizer seed); paired FA + NSA runs use the same
    `data_seed` so they consume tokens in the same order. The `tokenizer`
    object is passed in (rather than constructed by name) so the same instance
    is shared with the Trainer's `processing_class` and saved alongside
    checkpoints.
    """
    from datasets import interleave_datasets

    if not components:
        raise ValueError("dataset.components must contain at least one source")
    if tokenizer.eos_token_id is None:
        raise ValueError(f"tokenizer {tokenizer!r} has no eos_token_id")

    sources = [_load_component(c) for c in components]
    order_seed = seed if data_seed is None else data_seed

    if len(sources) == 1:
        mixed = sources[0]
    else:
        probs = [float(c["probability"]) for c in components]
        total = sum(probs)
        if total <= 0:
            raise ValueError(f"component probabilities must sum to >0; got {total}")
        probs = [p / total for p in probs]
        mixed = interleave_datasets(
            sources,
            probabilities=probs,
            seed=order_seed,
            stopping_strategy="all_exhausted",
        )

    if shuffle_buffer > 0:
        mixed = mixed.shuffle(buffer_size=shuffle_buffer, seed=order_seed)

    return PackedTextDataset(
        source=mixed,
        tokenizer=tokenizer,
        seq_len=seq_len,
        eos_token_id=int(tokenizer.eos_token_id),
    )


# ----------------------------------------------------------------------------
# Collator: rows -> (B, T) batch + batch-global cu_seqlens
# ----------------------------------------------------------------------------

class PackedSeqCollator:
    """Stack packed rows into a (B, T) batch.

    `position_ids` carries the segment-boundary information: it resets to 0
    at every independent attention sequence start, so the model can derive
    `cu_seqlens` from it (`nsa.modeling.model._derive_cu_seqlens`). We do
    not pass `doc_lens` or `cu_seqlens` through to the model — the former is
    redundant with `position_ids`, and the latter would be silently
    truncated by Accelerate's dispatcher.
    """

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        seq_len = len(features[0]["input_ids"])
        for row_idx, feature in enumerate(features):
            running = sum(feature["doc_lens"])
            if running != seq_len:
                raise ValueError(
                    f"row {row_idx} doc_lens sum to {running}, "
                    f"expected packed row length {seq_len}"
                )

        return {
            "input_ids":    torch.tensor([f["input_ids"]    for f in features], dtype=torch.long),
            "labels":       torch.tensor([f["labels"]       for f in features], dtype=torch.long),
            "position_ids": torch.tensor([f["position_ids"] for f in features], dtype=torch.long),
        }

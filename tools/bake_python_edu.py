"""Pre-bake `HuggingFaceTB/smollm-corpus / python-edu` to local parquet shards.

The HF parquet rows for python-edu only contain `blob_id` references — the
real Python source text lives on Software Heritage's public S3 bucket at
`s3://softwareheritage/content/<blob_id>` (gzip). This script resolves all
(or `--max-rows`) blob_ids to text via parallel anonymous S3 GETs and writes
a directory of zstd-compressed parquet shards with a single `text` column.

Throughput is bounded by S3 GET latency (~50-200 ms per blob, single
connection). We compensate with a wide thread pool and a matched boto3
connection pool. Default 256 workers ≈ 2-3K rows/sec sustained on Unity.
At ~7.8M rows the full bake should land in roughly 45-90 minutes.

Run from the repo root:

    python tools/bake_python_edu.py --max-rows 1000          # smoke test
    python tools/bake_python_edu.py                          # full bake

The output directory holds shards `shard-00000.parquet`, `shard-00001.parquet`,
.... Restarting after an interrupted run skips already-written shards (the
underlying HF parquet stream is deterministic in row order, so we just
fast-forward past the rows that fed completed shards).

Once the bake finishes, point the YAML config component at the directory
glob:

    - name: HuggingFaceTB/smollm-corpus
      config: python-edu       # informational only when path is set
      path:   ./datasets/python-edu/*.parquet
      probability: 0.02
"""
from __future__ import annotations

import argparse
import gzip
import sys
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import boto3
import pyarrow as pa
import pyarrow.parquet as pq
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError
from datasets import load_dataset


DEFAULT_OUT = Path("./datasets/python-edu")
DATASET_NAME = "HuggingFaceTB/smollm-corpus"
DATASET_CONFIG = "python-edu"
S3_BUCKET = "softwareheritage"


# ----------------------------------------------------------------------------
# S3 fetch
# ----------------------------------------------------------------------------

# Module-level client; boto3 clients are thread-safe and connection-pooled.
_S3_CLIENT = None


def _make_s3_client(max_pool_connections: int):
    """Anonymous S3 client sized for high-concurrency fetches.

    The default `botocore` connection pool is 10, which silently bottlenecks
    a 256-thread workload (most threads block on connection acquisition).
    `adaptive` retry mode handles transient 503 / throttling responses.
    """
    return boto3.client(
        "s3",
        config=Config(
            signature_version=UNSIGNED,
            max_pool_connections=max_pool_connections,
            retries={"max_attempts": 5, "mode": "adaptive"},
        ),
    )


def _get_s3_client(max_pool_connections: int):
    global _S3_CLIENT
    if _S3_CLIENT is None:
        _S3_CLIENT = _make_s3_client(max_pool_connections)
    return _S3_CLIENT


def _fetch_blob_text(blob_id: str, max_pool_connections: int) -> str | None:
    """Anonymous read of `s3://softwareheritage/content/<blob_id>` (gzipped).

    Returns `None` when the blob no longer exists in the archive (`NoSuchKey`)
    — Software Heritage processes copyright/license takedowns that remove
    individual content blobs while leaving the metadata in place. Empirical
    miss rates on The Stack v2 derivatives are well under 0.1%. Other S3
    errors (auth, network, throttling-after-retries) propagate.

    Direct `get_object` is used instead of `smart_open` because the latter's
    `Reader.__init__` issues a `seek(0)` that triggers an extra HEAD/GET
    round-trip per blob — for ~2 KB files that doubles wall time.
    """
    s3 = _get_s3_client(max_pool_connections)
    try:
        resp = s3.get_object(Bucket=S3_BUCKET, Key=f"content/{blob_id}")
    except ClientError as exc:
        if exc.response["Error"]["Code"] == "NoSuchKey":
            return None
        raise
    return gzip.decompress(resp["Body"].read()).decode("utf-8", errors="ignore")


# ----------------------------------------------------------------------------
# Shard writing
# ----------------------------------------------------------------------------

def _write_shard(out_dir: Path, idx: int, texts: list[str]) -> Path:
    table = pa.table({"text": pa.array(texts, type=pa.string())})
    path = out_dir / f"shard-{idx:05d}.parquet"
    tmp = out_dir / f".shard-{idx:05d}.parquet.tmp"
    pq.write_table(table, tmp, compression="zstd")
    tmp.rename(path)
    return path


def _existing_shards(out_dir: Path) -> int:
    """Return the count of contiguous `shard-NNNNN.parquet` files starting at 0."""
    idx = 0
    while (out_dir / f"shard-{idx:05d}.parquet").exists():
        idx += 1
    return idx


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------

def _human_bytes(n: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    f = float(n)
    while f >= 1024 and i + 1 < len(units):
        f /= 1024
        i += 1
    return f"{f:.1f} {units[i]}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help=f"Output directory (default: {DEFAULT_OUT})")
    ap.add_argument("--max-rows", type=int, default=None,
                    help="Stop after fetching this many rows (smoke testing).")
    ap.add_argument("--workers", type=int, default=256,
                    help="ThreadPoolExecutor size + S3 connection pool size.")
    ap.add_argument("--shard-size", type=int, default=50_000,
                    help="Rows per output parquet shard.")
    ap.add_argument("--in-flight", type=int, default=None,
                    help="Max in-flight S3 GETs (default: 4 * workers).")
    args = ap.parse_args()

    in_flight_cap = args.in_flight if args.in_flight is not None else 4 * args.workers

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    skip_shards = _existing_shards(out)
    skip_rows = skip_shards * args.shard_size

    print("=" * 72, flush=True)
    print(f"Bake: {DATASET_NAME} / {DATASET_CONFIG}", flush=True)
    print(f"  output dir         : {out}", flush=True)
    print(f"  workers            : {args.workers}", flush=True)
    print(f"  in-flight cap      : {in_flight_cap}", flush=True)
    print(f"  shard size (rows)  : {args.shard_size:,}", flush=True)
    print(f"  max rows           : {args.max_rows if args.max_rows else 'all'}", flush=True)
    if skip_shards:
        print(f"  RESUMING: {skip_shards} shards already on disk -> "
              f"skipping {skip_rows:,} source rows", flush=True)
    print("=" * 72, flush=True)

    print("Opening source stream...", flush=True)
    src = load_dataset(
        DATASET_NAME, DATASET_CONFIG, split="train", streaming=True,
    )

    # Fast-forward past completed shards. Metadata stream is fast — no S3
    # fetches happen during this skip.
    iterator = iter(src)
    if skip_rows:
        t_skip = time.time()
        for i in range(skip_rows):
            try:
                next(iterator)
            except StopIteration:
                print(f"Source exhausted during skip at row {i}; nothing to do.",
                      flush=True)
                return
            if (i + 1) % 200_000 == 0:
                rate = (i + 1) / (time.time() - t_skip)
                print(f"  skipped {i + 1:,} / {skip_rows:,} rows  "
                      f"({rate:.0f} rows/sec)", flush=True)
        print(f"  skipped {skip_rows:,} rows in {time.time() - t_skip:.1f}s",
              flush=True)

    if args.max_rows is not None:
        remaining = max(0, args.max_rows - skip_rows)
        print(f"  --max-rows: will fetch up to {remaining:,} more rows.",
              flush=True)
    else:
        remaining = None

    print(f"Fetching with {args.workers} concurrent S3 GETs...", flush=True)

    # Bounded in-flight pool: keep up to `in_flight_cap` futures pending; for
    # each future we resolve, submit the next row. This caps memory and
    # guarantees the pool stays saturated. `seen` advances on every result
    # (success or miss), `completed` only on success — used so the rate
    # printout reflects actual throughput.
    submitted = 0
    seen = 0
    completed = 0
    misses = 0
    bytes_total = 0
    shard_idx = skip_shards
    text_buf: list[str] = []
    in_flight: deque[Future[str | None]] = deque()

    def _submit_next() -> bool:
        nonlocal submitted
        if remaining is not None and submitted >= remaining:
            return False
        try:
            row = next(iterator)
        except StopIteration:
            return False
        in_flight.append(pool.submit(_fetch_blob_text, row["blob_id"], args.workers))
        submitted += 1
        return True

    t0 = time.time()
    last_log = t0
    log_every_rows = max(args.shard_size // 5, 1_000)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        # Prime the pipeline.
        for _ in range(in_flight_cap):
            if not _submit_next():
                break

        while in_flight:
            future = in_flight.popleft()
            text = future.result()
            seen += 1

            _submit_next()

            if text is None:
                misses += 1
                if misses <= 5 or misses % 100 == 0:
                    print(f"  [miss #{misses}] blob unavailable "
                          f"(NoSuchKey) — skipping", flush=True)
                continue

            text_buf.append(text)
            bytes_total += len(text.encode("utf-8", errors="ignore"))
            completed += 1

            if len(text_buf) >= args.shard_size:
                t_w = time.time()
                path = _write_shard(out, shard_idx, text_buf)
                size = path.stat().st_size
                elapsed = time.time() - t0
                rate = seen / elapsed if elapsed > 0 else 0.0
                print(
                    f"[{elapsed:7.1f}s] wrote {path.name}  "
                    f"({_human_bytes(size):>9})  "
                    f"kept={completed:>9,}  miss={misses:>5,}  "
                    f"seen-rate={rate:6.0f}/s  "
                    f"in-flight={len(in_flight):>4}  "
                    f"shard-write={time.time() - t_w:.2f}s",
                    flush=True,
                )
                shard_idx += 1
                text_buf.clear()
                last_log = time.time()
            elif seen % log_every_rows == 0 and time.time() - last_log > 5:
                elapsed = time.time() - t0
                rate = seen / elapsed if elapsed > 0 else 0.0
                print(
                    f"[{elapsed:7.1f}s] progress  kept={completed:>9,}  "
                    f"miss={misses:>5,}  seen-rate={rate:6.0f}/s  "
                    f"in-flight={len(in_flight):>4}",
                    flush=True,
                )
                last_log = time.time()

        # Flush partial shard.
        if text_buf:
            path = _write_shard(out, shard_idx, text_buf)
            print(f"[{time.time() - t0:7.1f}s] wrote final partial shard "
                  f"{path.name} ({len(text_buf):,} rows)", flush=True)

    elapsed = time.time() - t0
    miss_rate = misses / max(seen, 1)
    print("=" * 72, flush=True)
    print(f"Done. seen={seen:,}  kept={completed:,}  miss={misses:,} "
          f"({miss_rate:.3%}) in {elapsed:.0f}s  "
          f"({seen / elapsed:.0f} seen/sec, "
          f"{_human_bytes(int(bytes_total / max(elapsed, 1e-6)))}/s text)",
          flush=True)
    print(f"Output: {out}", flush=True)
    print(f"Total uncompressed text: {_human_bytes(bytes_total)}", flush=True)
    if misses > 0:
        print(f"NOTE: {misses:,} blobs were unavailable (NoSuchKey). This is "
              f"normal for Software Heritage takedowns at <0.1% rates.",
              flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted; partial shards are intact and will be picked up on resume.",
              file=sys.stderr, flush=True)
        sys.exit(130)

# NSA Reproduction

A from-scratch reproduction of *Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention* (Yuan et al. 2025, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089)) for UMass CS 690AB Spring 2026.

The accompanying writeup is in [report.pdf](report.pdf).

This repository contains:

- An own Triton kernel implementation of NSA's three sparse branches — compressed attention, routing / top-k selection, and selection attention — covering forward and backward.
- A reference PyTorch implementation used as the correctness oracle.
- A small NSA Llama-style model and a same-architecture full-attention baseline.
- Pretraining scripts (HuggingFace `Trainer`-based) on the SmolLM v1 corpus mixture for Stage 1 (4k) and a SmolLM2-style long-context recipe for YaRN-extended Stage 2 (16k), mirroring (at half-scale) the paper's training pipeline.

Models save in standard HuggingFace format and load via `AutoModelForCausalLM.from_pretrained(<ckpt>)`. This repo deliberately ships no evaluation scripts — see [Evaluation](#evaluation) below for how we ran HELMET and lm-evaluation-harness against the resulting checkpoints.

## Setup

**Requirements:**

- Python 3.12
- CUDA 12.8 toolkit (sm_80 — A100 or newer)
- PyTorch with the cu128 build — install per [pytorch.org](https://pytorch.org/get-started/locally/)
- FlashAttention-2 — install per [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention#installation-and-features)
- The remaining Python deps: `pip install -r requirements.txt`
- This package, editable: `pip install -e .`

Use whatever package manager you prefer (pip, uv, conda, etc.). Tested on UMass Unity cluster, A100-SXM4-80GB and GH200, CUDA 12.8, Python 3.12 with a uv-managed venv.

Verify:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python -c "import flash_attn; print(flash_attn.__version__)"
python -c "from nsa.modeling import NSAForCausalLM; print('ok')"
pytest tests/      # every Triton kernel has a parity test against the naive PyTorch reference
```

## Data preparation

Most components stream directly from HF Hub (`fineweb-edu-dedup`,
`cosmopedia-v2`, `pg19`, `dclm-edu`, `fineweb-edu`) with no extra setup —
the YAML names are the `(name, config)` pairs that
`load_dataset(..., streaming=True)` consumes.

**`python-edu` is the exception.** Its parquet rows ship Software Heritage
`blob_id` references rather than the source text; the canonical recipe is to
read each blob from the public AWS Open Data S3 bucket
`s3://softwareheritage/content/<blob_id>` (anonymous, free, gzipped). Two
loading paths are supported:

1. **Live S3 fetch** — `data._fetch_softwareheritage_blob` resolves blob_ids
   on the fly inside the dataloader. This is the default when a component
   uses `name: HuggingFaceTB/smollm-corpus` + `config: python-edu`. It works
   out of the box but adds 100-200 ms per example, which is fine for debug
   runs (2% mix probability) and prohibitive for the full Stage 1 budget
   (~280K source rows × ~150 ms ≈ 12 hours of latency on the data path).

2. **Pre-bake to local parquet (recommended for any real run).** Run the
   bake once; it concurrently resolves all blob_ids to text and writes
   zstd-compressed parquet shards. Then point the YAML at the local glob:

   ```bash
   python tools/bake_python_edu.py --output-dir ./datasets/python-edu --max-rows 1_000_000
   ```

   ```yaml
   # in pretrain_configs/<stage>.yaml
   - path:        ./datasets/python-edu/shard-*.parquet
     split:       train
     probability: 0.02
   ```

   The bake is resumable — restarting picks up after the last fully-written
   shard. Run inside slurm or `nohup` for any long bake; an SSH disconnect
   will kill the process.

**Stage 2 disjoint-by-files (`file_skip`).** Stage 2 continues training from
Stage 1's checkpoint, but the data pipeline is reseeded from row 0 of every
shared component. Without intervention, Stage 2's first tokens of each
shared component would be a strict subset of what Stage 1 already saw. To
avoid that, each shared component in `stage2_16k.yaml` carries a `file_skip:
K` field that drops the first K parquet files from the resolved
`data_files` list — Stage 2 opens only files [K:], which Stage 1 never
reaches within its token budget. Boundary values are computed as
`(stage1_tokens × probability) ÷ (avg_tokens_per_doc × rows_per_file)` with
~50% buffer for interleave variance. We slice at the file-list level rather
than via `IterableDataset.skip()` because the latter has a boundary-equality
bug on streaming parquet (yields the wrong shard whole when the skip lines
up with a shard boundary).

## Run

```bash
# Pretrain — Stage 1 (from-scratch). --model-config picks the architecture +
# tokenizer. --run-name names the checkpoint dir + wandb run (default = the
# model-config stem).
python pretrain.py \
    --model-config    model_configs/full_attention_366m.yaml \
    --pretrain-config pretrain_configs/current/gh200/366m_fa_stage1_4b.yaml \
    --run-name        fa-baseline

# Pretrain — Stage 2 (YaRN-extended to 16k, continued training).
# Architecture and tokenizer are loaded from the Stage 1 checkpoint dir
# resolved by `init_from: stage1/{run_name}` in the YAML, so no
# --model-config is needed; just match the Stage 1 --run-name.
python pretrain.py \
    --pretrain-config pretrain_configs/current/gh200/366m_fa_stage2_500m.yaml \
    --run-name        fa-baseline

# Throughput probe to lock in (per_device_batch_size, grad_accum) before launch
python tools/throughput.py \
    --model-config    model_configs/full_attention_366m.yaml \
    --pretrain-config pretrain_configs/current/gh200/366m_fa_stage1_4b.yaml

# Kernel speed sweep — produces the JSON the paper figures are built from
python tools/bench_nsa.py --output reports/bench_nsa.json
```

`--init-from <PATH>` loads weights only — optimizer/scheduler/RNG start fresh
(Stage 2 default). `--resume-from <PATH>` is reserved for continuing an
interrupted same-stage run; Trainer restores the full state from the
checkpoint. The two are mutually exclusive. `--model-config` is required
for from-scratch runs only — Stage 2 / `--init-from` / `--resume-from`
load the architecture and tokenizer from the checkpoint.

Cluster-specific Slurm wrappers are intentionally not shipped — wrap
`python pretrain.py ...` in whatever scheduler script your environment
needs. The configs under `pretrain_configs/current/gh200/` are the
canonical paired (FA, NSA) × (Stage 1, Stage 2) set; see
`pretrain_configs/README.md` for the full table.

## Evaluation

Models save in standard HuggingFace format, so any evaluation tool that
loads via `AutoModelForCausalLM.from_pretrained` works against the
checkpoints. We do not ship evaluation runners. For the two suites used in
the report:

- Long-context: [HELMET](https://github.com/princeton-nlp/HELMET)
- Short-context: [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)

## Project structure

```
.
├── pyproject.toml                 declares the `nsa` package
├── pretrain.py                    HF Trainer pretraining entry point
├── data.py                        HF datasets streaming + tokenization + packing
├── nsa/
│   ├── training.py                Liger Kernel + FLCE wiring shared by pretrain.py + tools/
│   └── modeling/
│       ├── config.py              NSAConfig
│       ├── model.py               NSAModel + NSAForCausalLM
│       └── attention/
│           ├── base.py            BaseAttention abstract class
│           ├── full.py            full-attention (FA2)
│           ├── naive_nsa.py       naive PyTorch NSA (correctness oracle)
│           ├── triton_nsa.py      production NSAttention nn.Module
│           └── kernels/           Triton kernels: compressed_attention.py, scores.py, selection.py
├── model_configs/                 YAML model recipes — (full / naive_nsa / triton_nsa) × (366m / 1b);
│                                  plus 110m FA + 126m NSA small backup pair
├── pretrain_configs/current/gh200/  YAML pretraining recipes (Stage 1 4k + Stage 2 16k, FA + NSA)
├── tools/
│   ├── bench_nsa.py               kernel speed sweep
│   ├── throughput.py              single-GPU throughput probe
│   └── bake_python_edu.py         pre-resolve python-edu blobs to local parquet
├── plots/
│   ├── make_efficiency_figures.py paper Fig. 6 analog from reports/report_bench_a100.json
│   └── efficiency_analysis.ipynb  interactive companion
├── reports/                       benchmark JSON outputs (paper figure data)
└── tests/                         pytest correctness suite
```

## Notes

Two other open-source NSA implementations exist that we cross-referenced for sanity-checking during development. Both are great projects worth checking out:

- [`fla-org/native-sparse-attention`](https://github.com/fla-org/native-sparse-attention)
- [`lucidrains/native-sparse-attention-pytorch`](https://github.com/lucidrains/native-sparse-attention-pytorch)

Per CS 690AB project rules, the code in this repo was independently written.

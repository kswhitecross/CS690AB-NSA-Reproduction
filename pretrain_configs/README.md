# Pretrain Configs

Two pretraining stages, two model sizes, two architectures. All configs in
`current/gh200/` are paired (one stage 1, one stage 2 per model × arch):

| Model size | Architecture       | Stage 1                        | Stage 2 (YaRN to 16k)            |
|------------|--------------------|--------------------------------|----------------------------------|
| 366M / 405M| Full / NSA         | `366m_fa_stage1_4b.yaml`       | `366m_fa_stage2_500m.yaml`       |
|            |                    | `404m_nsa_stage1_4b.yaml`      | `404m_nsa_stage2_500m.yaml`      |
| 110M / 126M (small backup) | Full / NSA | `110m_fa_stage1_2b.yaml` | `110m_fa_stage2_250m.yaml`       |
|            |                    | `126m_nsa_stage1_2b.yaml`      | `126m_nsa_stage2_250m.yaml`      |

Stage 1 trains from scratch at 4k context. Stage 2 continues training from
the matching Stage 1 checkpoint with YaRN-extended RoPE to 16k.

The configs are tuned for a single GH200; the same shapes also fit on a
single A100 with `per_device_train_batch_size` halved. Default paths
(`./datasets/python-edu/`, `./checkpoints/stage{1,2}/{run_name}`) are
relative to the repo root — edit the YAML if you want a different layout.

Logging conventions (set by `pretrain.py`):

- `metrics.jsonl` under the run output directory.
- `diagnostics.jsonl` under the run output directory.
- `PROGRESS\tstep=... elapsed=... remaining=... eta=...` lines in stdout for
  `tail -f` on cluster logs.
- `METRICS_JSON\t{...}` and `DIAGNOSTIC_JSON\t{...}` lines in stdout.

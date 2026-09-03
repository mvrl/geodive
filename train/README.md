# Training

The training folder contains adapter recipes and slim-checkpoint export.

| File | Purpose |
|---|---|
| `train.py` | Train an image or text adapter. |
| `export.py` | Export one slim adapter checkpoint. |
| `config.yaml` | Released image-adapter recipe. |
| `config_text.yaml` | Text-tower LoRA recipe. |
| `config_smoke.yaml` | Small image training smoke recipe. |
| `config_bound_smoke.yaml` | Small joint-bound smoke recipe. |
| `config_heldout_overlap.yaml` | Held-out overlap recipe. |
| `export.yaml` | Slim-checkpoint export recipe. |

```bash
uv run --locked python train/train.py --config train/config.yaml --device cpu
uv run --locked python train/export.py --config train/export.yaml
```

Use `--seed`, `--output`, or `--overwrite` when a script exposes that operation; `--dry-run` resolves the configuration, its paths, and the roots without touching data.

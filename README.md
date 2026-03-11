# Three Sun Simulation + FedBKDMS Training Stack

This repository now includes a **paper-aligned implementation scaffold** for:

**"Heterogeneous Federated Learning Framework for IIoT Based on Selective Knowledge Distillation"**
(IEEE TII, 2025)

## What is implemented

- Heterogeneous client models (`tiny`, `small`, `medium`) + server model (`large`)
- Bidirectional-style federated distillation loop over a shared dataset proxy
- Logit distillation + feature-map distillation
- Hard sample selection for feature transfer
- Communication-overhead tracking (MB)
- Cold-start server pretraining stage
- Python 3.12 virtual environment setup
- GPU execution support with CUDA auto-detection
- Dataset download pipeline via `datasets.yaml`
- Background training launcher with PID/log files

---

## Project structure

- `configs/fedbkdms.yaml` — training/config parameters
- `src/fedbkdms/` — model, client/server, KD losses, data loading, utils
- `src/run_fedbkdms.py` — main training entrypoint
- `scripts/setup_env.sh` — Python 3.12 venv + deps install
- `scripts/download_datasets.py` — downloads datasets listed in config
- `scripts/start_training_bg.sh` — launches training in background
- `logs/` — training logs and PID
- `outputs/fedbkdms/` — saved model + history

---

## 1) Environment setup (Python 3.12)

```bash
bash scripts/setup_env.sh
. .venv/bin/activate
```

## 2) Configure and download datasets

Current default in `datasets.yaml`:
- CWRU Bearing NumPy archive mirror

Download:

```bash
. .venv/bin/activate
python scripts/download_datasets.py
```

## 3) Run training (foreground)

```bash
. .venv/bin/activate
PYTHONPATH=src python src/run_fedbkdms.py --config configs/fedbkdms.yaml
```

## 4) Run training in background

```bash
chmod +x scripts/start_training_bg.sh
./scripts/start_training_bg.sh
```

Check status:

```bash
cat logs/train.pid
ps -fp $(cat logs/train.pid)
tail -f logs/train_*.log
```

Stop training:

```bash
kill $(cat logs/train.pid)
```

## 5) Outputs

After completion:
- `outputs/fedbkdms/history.json`
- `outputs/fedbkdms/server_model.pt`

---

## Notes on paper fidelity

This implementation captures the core method family from the paper:
- heterogeneous FL clients,
- selective knowledge transfer via hard samples,
- logits + feature-map distillation,
- communication-awareness.

If you want strict reproduction of every table/figure, plug in the exact proprietary IIoT datasets, preprocessing, and paper-specific architecture/hyperparameter schedule for each machinery task.

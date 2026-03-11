from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from fedbkdms.client import Client
from fedbkdms.data import load_npz_or_synthetic
from fedbkdms.distill import select_hard_sample_indices
from fedbkdms.server import Server
from fedbkdms.utils import ensure_dir, estimate_tensor_bytes, select_device, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/fedbkdms.yaml")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    set_seed(cfg["seed"])
    device = select_device(cfg.get("device", "cuda"))
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    n_clients = len(cfg["clients"])
    n_classes = int(cfg["num_classes"])
    seq_len = int(cfg["sequence_length"])

    split = load_npz_or_synthetic(
        npz_path=cfg["paths"]["dataset_npz"],
        n_clients=n_clients,
        n_classes=n_classes,
        seq_len=seq_len,
    )

    clients = [Client(model_kind=c["model"], n_classes=n_classes, device=device) for c in cfg["clients"]]
    server = Server(n_classes=n_classes, device=device)

    # Cold start pretraining from shared/public proxy
    server.pretrain(split.x_shared, split.y_shared, epochs=2)

    tr = cfg["training"]
    history: list[dict] = []
    comm_bytes = 0

    for round_id in range(1, tr["rounds"] + 1):
        client_logits, client_feats, hard_idx = [], [], []

        for c, (x_local, y_local) in zip(clients, split.client_sets):
            c.local_train(x_local, y_local, epochs=tr["local_epochs"], lr=tr["lr_client"])
            logits, feat = c.infer_shared(split.x_shared)
            idx = select_hard_sample_indices(logits, split.y_shared, ratio=tr["hard_ratio"])

            client_logits.append(logits)
            client_feats.append(feat)
            hard_idx.append(idx)

            comm_bytes += estimate_tensor_bytes(logits)
            comm_bytes += estimate_tensor_bytes(feat[idx])

        loss = server.distill_round(
            split.x_shared,
            split.y_shared,
            client_logits,
            client_feats,
            hard_idx,
            lr=tr["lr_server"],
            alpha_ce=tr["alpha_ce"],
            alpha_logit=tr["alpha_logit"],
            alpha_feature=tr["alpha_feature"],
            temperature=tr["temperature"],
        )

        row = {"round": round_id, "server_loss": loss, "comm_mb": comm_bytes / (1024**2)}
        history.append(row)
        print(f"round={round_id} server_loss={loss:.4f} comm_mb={row['comm_mb']:.2f}")

    out = Path(cfg["paths"]["output_root"])
    ensure_dir(str(out))
    (out / "history.json").write_text(json.dumps(history, indent=2))
    torch.save(server.model.state_dict(), out / "server_model.pt")
    print(f"Saved outputs to {out}")


if __name__ == "__main__":
    main()

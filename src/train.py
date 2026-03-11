from __future__ import annotations

import argparse
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training entrypoint")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = torch.nn.Sequential(
        torch.nn.Linear(128, 256),
        torch.nn.ReLU(),
        torch.nn.Linear(256, 10),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        x = torch.randn(args.batch_size, 128, device=device)
        y = torch.randint(0, 10, (args.batch_size,), device=device)
        logits = model(x)
        loss = loss_fn(logits, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        print(f"epoch={epoch+1}/{args.epochs} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()

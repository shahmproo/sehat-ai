#!/usr/bin/env python3
"""
Step 4 — Training (Google Colab par chalana hai).

Colab mein:
  1. Runtime > Change runtime type > GPU (T4) select karo
  2. sehat-ai folder upload karo (ya Drive se mount karo)
  3. !python train.py

Training ka matlab: model ko corpus bar bar parhao, har dafa agla
token predict karne ki ghalti (loss) napo, aur weights ko thora thora
theek karte jao. Loss kam hota jaye to matlab AI seekh rahi hai.
"""
import time
from pathlib import Path

import torch

from model import SehatGPT, Config
from tokenizer import BPETokenizer

ROOT = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Training settings
BATCH_SIZE = 24
LEARNING_RATE = 3e-4
MAX_ITERS = 4000
EVAL_INTERVAL = 250
CHECKPOINT = ROOT / "sehat_gpt.pt"


def get_batch(data, block_size):
    ix = torch.randint(len(data) - block_size, (BATCH_SIZE,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def estimate_loss(model, data, block_size, iters=50):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = get_batch(data, block_size)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def main():
    print(f"Device: {DEVICE}")
    text = (ROOT / "data" / "corpus.txt").read_text(encoding="utf-8")
    tok = BPETokenizer.load(ROOT / "data" / "vocab.json")
    ids = tok.encode(text)
    print(f"Corpus: {len(ids):,} tokens")

    # 90% training, 10% test (test par model ne pehle nahi parha hoga)
    n = int(0.9 * len(ids))
    train_data = torch.tensor(ids[:n], dtype=torch.long)
    val_data = torch.tensor(ids[n:], dtype=torch.long)

    config = Config()
    config.vocab_size = len(tok.vocab)
    model = SehatGPT(config).to(DEVICE)
    print(f"Model: {model.num_params()/1e6:.2f}M parameters")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)

    start = time.time()
    best_val = float("inf")
    for it in range(MAX_ITERS + 1):
        if it % EVAL_INTERVAL == 0:
            train_loss = estimate_loss(model, train_data, config.block_size)
            val_loss = estimate_loss(model, val_data, config.block_size)
            print(f"Step {it:5d} | train loss {train_loss:.3f} | "
                  f"val loss {val_loss:.3f} | {time.time()-start:.0f}s")
            # Sirf sab se behtar checkpoint save karo (overfitting se bachao)
            if val_loss < best_val:
                best_val = val_loss
                torch.save({
                    "model_state": model.state_dict(),
                    "config": vars(config),
                    "step": it,
                    "val_loss": val_loss,
                }, CHECKPOINT)
                print(f"          ^ naya best model save ho gaya (val {val_loss:.3f})")

        x, y = get_batch(train_data, config.block_size)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    print(f"\nTraining mukammal. Model save ho gaya: {CHECKPOINT}")
    print("Ab chat.py chala kar apni AI se baat karo.")


if __name__ == "__main__":
    main()

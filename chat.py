#!/usr/bin/env python3
"""
Step 5 — Apni AI se baat karo.

    python chat.py

Sawal likho, model Roman Urdu mein jawab generate karega.
Note: pehla version chhota hai — jawab kabhi ajeeb bhi ho sakta hai.
Data aur training barhayegi to jawab behtar hote jayenge.
Rule engine (lab-report-explainer) ke saath jorna agla phase hai,
taake values/range wali accuracy hamesha pakki rahe.
"""
from pathlib import Path

import torch

from model import SehatGPT, Config
from tokenizer import BPETokenizer

ROOT = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    ckpt = torch.load(ROOT / "sehat_gpt.pt", map_location=DEVICE)
    config = Config()
    for k, v in ckpt["config"].items():
        setattr(config, k, v)
    model = SehatGPT(config).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Model load ho gaya (step {ckpt['step']}, "
          f"val loss {ckpt['val_loss']:.3f})")
    return model


def main():
    tok = BPETokenizer.load(ROOT / "data" / "vocab.json")
    model = load_model()
    print("\nSehat AI tayyar hai. Sawal likho (band karne ke liye 'exit'):\n")
    while True:
        sawal = input("Tum: ").strip()
        if sawal.lower() in ("exit", "quit", "band"):
            print("Allah Hafiz. Sehat ka khayal rakho.")
            break
        if not sawal:
            continue
        prompt = f"Sawal: {sawal}\nJawab:"
        ids = torch.tensor([tok.encode(prompt)], dtype=torch.long,
                           device=DEVICE)
        out = model.generate(ids, max_new_tokens=120,
                             temperature=0.7, top_k=40)
        jawab = tok.decode(out[0].tolist())
        # Sirf Jawab wala hissa dikhao, aglay Sawal se pehle rok do
        jawab = jawab.split("Jawab:", 1)[-1].split("Sawal:")[0].strip()
        print(f"\nSehat AI: {jawab}\n")


if __name__ == "__main__":
    main()

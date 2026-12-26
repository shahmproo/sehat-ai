#!/usr/bin/env python3
"""
Step 3 — Transformer model scratch se (PyTorch).

Yehi architecture hai jis par ChatGPT bana hai, bas chhota version.
Teen hissay hain:
  1. Embedding  — har token number ko ek vector (numbers ki list) mein badalna.
                  Milte-julte alfaaz ke vectors qareeb hotay hain.
  2. Attention  — har lafz baaki alfaaz ko "dekhta" hai aur samajhta hai
                  ke kis lafz par kitni tawajjo deni hai.
                  Maslan "Hb kam hai" mein "kam" ka talluq "Hb" se hai.
  3. FeedForward — har lafz ki maloomat ko process karke aglay lafz ki
                  prediction ke liye tayyar karna.

Model ka kaam sirf ek hai: pichlay tokens dekh kar agla token predict karna.
Yehi ek kaam arabon dafa dohra kar AI "bolna" seekhti hai.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Config:
    vocab_size = 4000     # hamaray tokenizer ki dictionary
    block_size = 512      # ek waqt mein kitne tokens dekh sakta hai (yaaddasht)
    n_embd = 512          # har token ke vector ka size
    n_head = 8            # attention ke "sar" — har sar alag talluq dekhta hai
    n_layer = 8           # transformer blocks ki tadaad (gehrai)
    dropout = 0.1         # overfitting rokne ke liye


class Head(nn.Module):
    """Ek attention head: alfaaz ke darmiyan talluq seekhta hai."""

    def __init__(self, config, head_size):
        super().__init__()
        self.key = nn.Linear(config.n_embd, head_size, bias=False)
        self.query = nn.Linear(config.n_embd, head_size, bias=False)
        self.value = nn.Linear(config.n_embd, head_size, bias=False)
        self.register_buffer(
            "tril", torch.tril(torch.ones(config.block_size, config.block_size)))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)      # (B, T, head_size) — "mere paas ye maloomat hai"
        q = self.query(x)    # (B, T, head_size) — "mujhe ye chahiye"
        v = self.value(x)    # (B, T, head_size) — asal maloomat

        # Har lafz ka baaki alfaaz se talluq (score)
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        # Mustaqbil ke alfaaz nahi dekh sakta — sirf pichlay (causal mask)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        return wei @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        head_size = config.n_embd // config.n_head
        self.heads = nn.ModuleList(
            [Head(config, head_size) for _ in range(config.n_head)])
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.ReLU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Ek transformer block: attention + feedforward, residual connections ke saath."""

    def __init__(self, config):
        super().__init__()
        self.sa = MultiHeadAttention(config)
        self.ffwd = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))     # residual: purani maloomat bhi rakho
        x = x + self.ffwd(self.ln2(x))
        return x


class SehatGPT(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.Sequential(
            *[Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.token_embedding(idx)
        pos = self.position_embedding(torch.arange(T, device=idx.device))
        x = self.blocks(tok + pos)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    model = SehatGPT()
    print(f"SehatGPT tayyar — {model.num_params()/1e6:.2f} million parameters")
    print("(ChatGPT ke arabon hain; hamara chhota hai lekin apna hai, "
          "aur sirf medical Roman Urdu ke liye hai)")
    x = torch.randint(0, Config.vocab_size, (2, 16))
    logits, loss = model(x, x)
    print(f"Test forward pass OK — logits shape {tuple(logits.shape)}, "
          f"shuru ka loss {loss.item():.2f} (training se kam hoga)")

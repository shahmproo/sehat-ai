#!/usr/bin/env python3
"""
Step 2 — Tokenizer scratch se (BPE — Byte Pair Encoding).

AI alfaaz nahi parhti, numbers parhti hai. Tokenizer text ko chhote
tukron (tokens) mein torr kar har tukre ko ek number deta hai.

BPE ka tareeqa:
  1. Har character se shuru karo.
  2. Jo do tukre sab se zyada saath aatay hain, unhein jor kar naya tukra banao.
  3. Ye amal dohrate raho jab tak matlooba vocab size na ho jaye.

Isi liye aam alfaaz ("hai", "mein", "report") ek token ban jatay hain,
aur mushkil alfaaz chhote tukron mein toot jatay hain.
"""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent
CORPUS = ROOT / "data" / "corpus.txt"
VOCAB_FILE = ROOT / "data" / "vocab.json"

SPECIAL = ["<pad>", "<unk>", "<sawal>", "<jawab>", "<end>"]


def pre_tokenize(text):
    """Text ko alfaaz aur nishanaat mein torro, space ko '_' se dikhao."""
    text = text.replace("Sawal:", "<sawal>").replace("Jawab:", "<jawab>")
    parts = re.findall(r"<sawal>|<jawab>|\w+|[^\w\s]|\s+", text)
    words = []
    for p in parts:
        if p.isspace():
            continue
        words.append(p)
    return words


class BPETokenizer:
    def __init__(self):
        self.merges = []          # seekhay huay joray, tartib se
        self.vocab = {}           # token -> id
        self.id_to_token = {}

    def train(self, text, vocab_size=4000):
        words = pre_tokenize(text)
        # Sirf sab se aam 20,000 alfaaz par merges seekho — tez aur kaafi hai
        word_freq = Counter(words)
        word_freq = Counter(dict(word_freq.most_common(4000)))
        splits = {w: list(w) + ["</w>"] for w in word_freq}

        base = set()
        for chars in splits.values():
            base.update(chars)
        vocab = SPECIAL + sorted(base)

        while len(vocab) < vocab_size:
            pairs = Counter()
            for w, chars in splits.items():
                for a, b in zip(chars, chars[1:]):
                    pairs[(a, b)] += word_freq[w]
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            if pairs[best] < 2:
                break
            self.merges.append(best)
            vocab.append(best[0] + best[1])
            for w, chars in splits.items():
                merged, i = [], 0
                while i < len(chars):
                    if i < len(chars) - 1 and (chars[i], chars[i + 1]) == best:
                        merged.append(chars[i] + chars[i + 1])
                        i += 2
                    else:
                        merged.append(chars[i])
                        i += 1
                splits[w] = merged

        self.vocab = {tok: i for i, tok in enumerate(vocab)}
        self.id_to_token = {i: tok for tok, i in self.vocab.items()}
        return self

    def _encode_word(self, word):
        if word in SPECIAL:
            return [word]
        chars = list(word) + ["</w>"]
        for a, b in self.merges:
            merged, i = [], 0
            while i < len(chars):
                if i < len(chars) - 1 and (chars[i], chars[i + 1]) == (a, b):
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(chars[i])
                    i += 1
            chars = merged
        return chars

    def encode(self, text):
        # Har lafz ek dafa encode karo, phir cache se lo — corpus bara hai,
        # bina cache ke ye ghanton le lega.
        cache = getattr(self, "_encode_cache", None)
        if cache is None:
            cache = self._encode_cache = {}
        ids = []
        for word in pre_tokenize(text):
            hit = cache.get(word)
            if hit is None:
                hit = [self.vocab.get(tok, self.vocab["<unk>"])
                       for tok in self._encode_word(word)]
                cache[word] = hit
            ids.extend(hit)
        return ids

    def decode(self, ids):
        tokens = [self.id_to_token.get(i, "<unk>") for i in ids]
        text = "".join(tokens).replace("</w>", " ")
        text = text.replace("<sawal>", "\nSawal:").replace("<jawab>", "\nJawab:")
        return re.sub(r"\s+([.,?!:])", r"\1", text).strip()

    def save(self, path=VOCAB_FILE):
        Path(path).write_text(json.dumps({
            "vocab": self.vocab,
            "merges": self.merges,
        }, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path=VOCAB_FILE):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls()
        tok.vocab = data["vocab"]
        tok.merges = [tuple(m) for m in data["merges"]]
        tok.id_to_token = {i: t for t, i in tok.vocab.items()}
        return tok


if __name__ == "__main__":
    text = CORPUS.read_text(encoding="utf-8")
    # BPE training ke liye namuna kaafi hai (poora corpus slow hoga)
    sample = text[:300_000]
    tok = BPETokenizer().train(sample, vocab_size=2000)
    tok.save()

    ids = tok.encode(sample)
    print(f"Vocab size: {len(tok.vocab)} tokens")
    print(f"Namuna corpus: {len(ids):,} tokens "
          f"({len(sample):,} characters se)")
    print(f"Har token average {len(sample)/len(ids):.1f} characters ka hai")

    sample = "Sawal: Meri Hemoglobin 11.2 g/dL hai, is ka kya matlab hai?"
    sample_ids = tok.encode(sample)
    print("\n--- Sample ---")
    print("Text:  ", sample)
    print("Tokens:", [tok.id_to_token[i] for i in sample_ids])
    print("IDs:   ", sample_ids)
    print("Wapis: ", tok.decode(sample_ids))
    assert tok.decode(tok.encode(text[:5000]))  # roundtrip sanity
    print("\nTokenizer tayyar aur save ho gaya: data/vocab.json")

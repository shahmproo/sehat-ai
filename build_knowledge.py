#!/usr/bin/env python3
"""
MedQuAD (NIH) data se knowledge base banana.
Source: https://github.com/abachaa/MedQuAD — CC BY 4.0
47,457 medical sawal-jawab, America ke National Institutes of
Health ki websites se. Sirf text data parha jata hai, koi code nahi.

Chalana: python build_knowledge.py /path/to/MedQuAD
Output:  data/knowledge.json
"""
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "knowledge.json"


def clean(text):
    text = re.sub(r"\s+", " ", text or "").strip()
    text = text.replace("Summary : ", "")
    return text


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/medquad")
    pairs, seen = [], set()
    for xml_file in sorted(src.rglob("*.xml")):
        try:
            root = ET.parse(xml_file).getroot()
        except ET.ParseError:
            continue
        focus = clean(root.findtext("Focus"))
        for qa in root.iter("QAPair"):
            q = clean(qa.findtext("Question"))
            a = clean(qa.findtext("Answer"))
            if not q or not a:
                continue
            if len(a) < 80 or len(a) > 12000:
                continue
            key = q.lower()
            if key in seen:
                continue
            seen.add(key)
            pairs.append({"focus": focus, "question": q, "answer": a})

    OUT.write_text(json.dumps(pairs, ensure_ascii=False), encoding="utf-8")
    print(f"Knowledge base tayyar: {len(pairs):,} sawal-jawab")
    print(f"File: {OUT} ({OUT.stat().st_size/1e6:.1f} MB)")
    print("\nSample:")
    for p in pairs[:2]:
        print(f"  [{p['focus']}] {p['question']}")
        print(f"  -> {p['answer'][:120]}...")


if __name__ == "__main__":
    main()

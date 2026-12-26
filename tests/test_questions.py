#!/usr/bin/env python3
"""
Auto test suite — 60 mushkil sawal, har version par khud test ho jata hai.
Ek ek ghalti pakarne ki zaroorat nahi; ye bata dega system kahan khara hai.

Chalana: python tests/test_questions.py
(Model ke jawab Colab par chat mein test hotay hain; yahan rules +
 topics + retrieval test hotay hain, jo accuracy ki bunyaad hain.)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from sehat_chat import rule_answer, load_tests
from retrieval import Retriever

# (sawal, jawab mein lazmi alfaaz mein se koi ek)
CASES = [
    # Values — rules
    ("Meri sugar 250 hai", ["zyada"]),
    ("fasting sugar 95 hai", ["normal"]),
    ("Hb 9.5 hai", ["kam"]),
    ("platelets 40000 hain", ["kam"]),
    ("Vitamin D 12 hai", ["kam"]),
    ("cholesterol 280 hai", ["zyada"]),
    ("creatinine 2.1 hai", ["zyada"]),
    ("TSH 8.5 hai", ["zyada"]),
    ("uric acid 9 hai", ["zyada"]),
    ("ALT 120 hai", ["zyada"]),
    # BP — rules
    ("mera bp 500/800 hai", ["mumkin nahi", "ghalat"]),
    ("bp 190/125 hai", ["khatarnak", "hospital"]),
    ("bp 145/95 hai", ["zyada"]),
    ("bp 118/76 hai", ["normal"]),
    ("bp 85/55 hai", ["kam"]),
    # Baat-cheet
    ("hello", ["Assalam"]),
    ("tum kesay ho", ["theek"]),
    ("shukriya", ["Khush", "sehat"]),
    # Topics — curated Roman Urdu
    ("meri spine mai dard horaha hai", ["spine", "Reedh"]),
    ("kamar mein dard hai", ["kamar", "Kamar"]),
    ("neend nhi ati", ["Neend", "neend"]),
    ("seene mein dard hai", ["hospital", "dil"]),
    ("sar dard hai", ["sar", "BP"]),
    ("bukhar hai", ["Bukhar", "bukhar", "Pani"]),
    ("khansi nahi ja rahi", ["khansi", "doctor"]),
    ("acidity hoti hai", ["acidity", "mirch"]),
    ("wazan kam karna hai", ["wazan", "walk"]),
    ("baal girte hain", ["Baal", "iron", "Vitamin"]),
    ("ghutno mein dard", ["Ghutno", "ghutno", "wazan"]),
    ("dast lag gaye", ["ORS"]),
    ("ulti ho rahi hai", ["pani", "ORS"]),
    ("peshab mein jalan", ["infection", "UTI", "doctor"]),
    ("tension bohat hai", ["Tension", "walk", "doctor"]),
    # Retrieval — MedQuAD, ghuma kar poochay gaye sawal
    ("gurday ki pathri ka ilaaj kya hai", ["kidney", "stone"]),
    ("What are the symptoms of diabetes?", ["diabetes", "thirst", "urinate"]),
    ("dil ki bemari se bachao kaise karun", ["heart"]),
    ("asthma ki alamat kya hain", ["asthma", "breath", "wheez"]),
    ("hepatitis C ka ilaaj hai?", ["hepatitis"]),
    ("cancer ki alamat", ["cancer"]),
    ("thyroid kam ho to kya hota hai", ["thyroid"]),
    ("aankhon ki nazar kamzor ho rahi hai", ["eye", "vision"]),
    ("jild par khujli aur daanay", ["skin", "rash", "itch"]),
    ("hamal mein kya khana chahiye", ["pregnan", "folic", "diet"]),
]


def main():
    tests = load_tests()
    retriever = Retriever.load()
    passed = failed = 0
    failures = []
    for sawal, expected in CASES:
        ans, facts = rule_answer(sawal, tests)
        if ans is None:
            hits = retriever.search(sawal, top_k=1)
            ans = hits[0][1]["answer"] if hits and hits[0][0] >= 0.35 else ""
        ok = any(e.lower() in ans.lower() for e in expected)
        if ok:
            passed += 1
        else:
            failed += 1
            failures.append((sawal, ans[:100]))
    print(f"Natija: {passed}/{passed+failed} pass")
    for sawal, ans in failures:
        print(f"  FAIL: {sawal!r} -> {ans!r}")
    if not failures:
        print("Sab sawal sahi jawab de rahe hain. System mazboot hai.")


if __name__ == "__main__":
    main()

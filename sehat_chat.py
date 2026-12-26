#!/usr/bin/env python3
"""
Sehat AI — Hybrid Chat: Rule Engine + Apna Model.

Usool: numbers rules se, baat-cheet model se.
  1. Rule engine sawal mein se test aur value pakarta hai,
     range se compare karke status (kam/normal/zyada) tay karta hai.
     Ye hissa kabhi ghalat nahi hota.
  2. Model ko tayyar facts ke saath jawab shuru karwaya jata hai,
     woh asaan alfaaz mein aage samjhata hai.
  3. Safety check: jawab mein ghalat number ya ulta status aye
     to model ka jawab rok kar tayyar template jawab bheja jata hai.
  4. Critical value par doctor wali warning rules se lazmi aati hai.

Chalana:  python sehat_chat.py
Rules test (bina model ke):  python sehat_chat.py --test-rules
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent
REF_FILE = ROOT / "data" / "reference_ranges.json"

COLLOQUIAL = {
    "hemoglobin": ["hb", "khoon"],
    "fasting_glucose": ["fasting sugar", "khali pait sugar"],
    "random_glucose": ["sugar"],
    "hba1c": ["teen mahinay wali sugar"],
    "platelets": ["platelet"],
    "creatinine": ["gurday wala test"],
    "alt": ["jigar wala test"],
}

GREETINGS = {
    "hello": "Assalam o alaikum! Mein Sehat AI hoon. Apni report ki koi value bataen, mein asaan alfaaz mein samjha dunga.",
    "hi": "Assalam o alaikum! Report ki konsi value samajhni hai?",
    "salam": "Wa alaikum assalam! Report ki konsi value samajhni hai?",
    "assalam o alaikum": "Wa alaikum assalam! Apni report ki values bataen, mein ek ek karke samjha dunga.",
    "tum kesay ho": "Mein theek hoon, shukriya poochne ke liye. Aap sunayen, sehat kaisi hai? Report ki koi value samajhni ho to bataen.",
    "tum kaisay ho": "Mein theek hoon, shukriya. Aap ki sehat kaisi hai? Koi report ya takleef samajhni ho to bataen.",
    "kya haal hai": "Alhamdulillah, sab theek hai. Aap sunayen, kya madad karun? Report ki value ya koi takleef bataen.",
    "kesay ho": "Mein theek hoon, shukriya. Aap sunayen, sehat kaisi hai?",
    "shukriya": "Khush aamdeed. Allah aap ko sehat de. Aur koi sawal ho to poochain.",
    "tumhara naam kya hai": "Mera naam Sehat AI hai. Mujhe Shahmeer ne scratch se banaya hai, taake har banda apni lab report asaan alfaaz mein samajh sakay.",
    "allah hafiz": "Allah Hafiz. Apni sehat ka khayal rakhen.",
    "bye": "Allah Hafiz. Sehat ka khayal rakhen.",
}


def bp_answer(message):
    """BP ki reading parse karke sahi jawab do. Na mile to None."""
    msg = message.lower()
    m = re.search(r"(\d{2,3})\s*/\s*(\d{2,3})", msg)
    if not m and not re.search(r"\bbp\b|blood pressure", msg):
        return None
    if not m:
        return None  # sirf ek number hai, topic router jawab dega
    sys_v, dia_v = int(m.group(1)), int(m.group(2))
    if sys_v > 300 or dia_v > 200 or sys_v < 50 or dia_v < 30:
        return (f"BP {sys_v}/{dia_v} aam tor par mumkin nahi hota — lagta hai reading "
                f"ghalat li gayi hai ya machine mein masla hai. Sakoon se beth kar, "
                f"5 minute araam ke baad dobara check karen. Agar dobara bhi aisi reading "
                f"aye ya tabiyat kharab hai to foran hospital jayen.")
    if dia_v >= sys_v:
        return (f"BP {sys_v}/{dia_v} mein doosra number pehle se zyada hai, aisa aam tor par "
                f"nahi hota — lagta hai numbers ultay likhay gaye hain, maslan {dia_v}/{sys_v}. "
                f"Sakoon se beth kar dobara check karen aur sahi tartib mein bataen.")
    if sys_v >= 180 or dia_v >= 120:
        return (f"🚨 Aap ka BP {sys_v}/{dia_v} hai, ye khatarnak hadd tak zyada hai "
                f"(hypertensive crisis). Foran hospital jayen, intezar na karen. "
                f"Seene mein dard, saans ki takleef ya nazar dhundli ho to ye emergency hai.")
    if sys_v >= 140 or dia_v >= 90:
        return (f"Aap ka BP {sys_v}/{dia_v} hai, ye zyada hai (normal 120/80 se kam hona chahiye). "
                f"Doctor ko dikhayen, namak kam karen, roz walk karen. "
                f"Dawa doctor hi shuru karega, khud se na len.")
    if sys_v >= 130 or dia_v >= 80:
        return (f"Aap ka BP {sys_v}/{dia_v} hai, ye normal se thora zyada hai. "
                f"Namak kam karen, roz 30 minute walk karen, wazan control rakhen, "
                f"aur kuch din baad dobara check karen. Bar bar zyada aye to doctor ko dikhayen.")
    if sys_v < 90 or dia_v < 60:
        return (f"Aap ka BP {sys_v}/{dia_v} hai, ye kam hai. Pani piyen, achanak kharay na hon. "
                f"Chakkar aye ya kamzori ho to doctor ko dikhayen.")
    return (f"Aap ka BP {sys_v}/{dia_v} hai, ye normal hai. Aise hi sehat ka khayal rakhen: "
            f"roz walk, namak munasib, neend poori.")

# Aam mozuaat ki curated maloomat — keyword match par yehi jawab jayega
# (model se zyada bharosa, kyunke ye reviewed hai). Ye chhota sa RAG hai.
TOPICS = [
    (["spine", "reedh"], "Reedh ki haddi (spine) ka dard aam tor par ghalat bethne, zyada dair bethne ya pathon ki kamzori se hota hai. Roz walk karen, bethne ka andaaz theek karen, wazan zyada hai to kam karen. Agar dard tang tak jaye, tang sunn ho, ya peshab rokne mein masla ho to foran doctor ko dikhayen."),
    (["kamar"], "Kamar ka dard aksar pathon ke khichao aur ghalat bethne se hota hai. Halki walk aur garam sek madad karta hai, zyada dair bistar par na leten. Dard 2 haftay se zyada rahe ya tang mein sunn pan aye to doctor ko dikhayen."),
    (["neend"], "Neend na ana aam masla hai. Sone se pehle mobile kam karen, chai/coffee shaam ke baad na piyen, roz ek hi waqt par sonay ki koshish karen aur din mein walk karen. Agar neend ka masla hafton rahe ya din mein thakan bohat ho to doctor ko dikhayen."),
    (["bp", "blood pressure"], "Blood pressure aam tor par 120/80 normal mana jata hai. Sirf ek number se faisla nahi hota, dono numbers chahiye hote hain, maslan 120/80. 140/90 ya zyada bar bar aye to doctor ko dikhayen. Namak kam karen aur roz walk karen."),
    (["thakan", "thaka"], "Thakan ki wajahen bohat si ho sakti hain: khoon ki kami, Vitamin D ya B12 ki kami, thyroid, ya neend ki kami. CBC, Vitamin D aur TSH test se wajah samajhne mein madad milti hai. Report karwa kar values mujhe bataen, mein samjha dunga."),
    (["seene", "seena"], "Seene ka dard kabhi halka na len. Agar dard dabao jaisa hai, baayein baazu ya jabray tak jata hai, pasina aata hai ya saans phoolta hai to FORAN hospital jayen, ye dil ka masla ho sakta hai."),
    (["sar dard", "sar mai dard", "sar mein dard", "headache"], "Neend ki kami, pani ki kami, aankhon ka number ya blood pressure sar dard ki aam wajahen hain. BP check karwayen. Achanak shadeed sar dard ho to foran hospital jayen."),
    (["bukhar"], "Pani zyada piyen, araam karen. Bukhar 3 din se zyada rahe, saans mein takleef ho ya halat bigray to foran doctor ko dikhayen. Khud se antibiotic na len."),
    (["khansi"], "2 haftay se zyada khansi ho to doctor ko dikhayen, khaas tor par agar balgham mein khoon aye, wazan kam ho ya raat ko pasina aye. TB ka test zaroori ho sakta hai."),
    (["acidity", "jalan", "tezab"], "Tez mirch, tali cheezein aur khali pait chai acidity barhati hai. Khana waqt par khayen, raat ko sonay se 2 ghantay pehle khana khatam karen. Seene mein jalan bar bar ho ya wazan kam ho to doctor ko dikhayen."),
    (["wazan kam"], "Wazan kam karne ka sahi tareeqa: meetha aur tali cheezein kam, roz 30 minute walk, khana waqt par aur miqdar mein kam. Haftay mein aadha kilo kam hona sehatmand raftaar hai."),
    (["wazan barha"], "Wazan barhane ke liye khana zyada aur ghizaiyat wala khayen: doodh, anda, gosht, daal, khajoor, meway. Roz exercise bhi karen. Agar wazan baghair wajah kam ho raha hai to doctor ko dikhayen."),
    (["baal"], "Baal girne ki aam wajahen: iron ya Vitamin D ki kami, thyroid, ya tension. CBC, ferritin, Vitamin D aur TSH test madad kartay hain."),
    (["ghutn"], "Ghutno ka dard wazan zyada honay ya umar ke saath joron ke ghisne se aam hai. Wazan kam karna aur tangon ke pathay mazboot karne wali exercise madad karti hai. Ghutna sooj jaye ya garam ho to doctor ko dikhayen."),
    (["gardan"], "Gardan ka dard aksar mobile/computer par jhuk kar bethne se hota hai. Screen aankhon ki satah par rakhen, har ghantay uth kar hilen. Haath sunn ho ya kamzori aye to doctor ko dikhayen."),
    (["dast"], "Sab se zaroori ORS hai, har dast ke baad ek glass. Pani ki kami khatarnak hoti hai. Agar dast mein khoon aye, bukhar tez ho ya chakkar aye to doctor ko dikhayen."),
    (["ulti"], "Thora thora pani ya ORS piyen, ek saath zyada na piyen. Agar ulti mein khoon aye, pait mein shadeed dard ho, ya pani bilkul na rukay to hospital jayen."),
    (["peshab"], "Peshab mein jalan aksar infection (UTI) ki alamat hai. Pani zyada piyen aur doctor ko dikhayen, urine test se wajah saaf hogi. Bukhar ya kamar dard saath ho to dair na karen."),
    (["tension", "udaas", "depression"], "Tension aur udaasi aam hain aur in ka ilaaj hai. Roz walk, neend poori, aur kisi qareebi bande se baat karna madad karta hai. Agar udaasi hafton rahe to doctor ya mahir-e-nafsiyat se milen, ye kamzori nahi, bemari hai."),
    (["smoking", "cigarette"], "Smoking chorna mushkil lekin mumkin hai. Ek tareekh tay karen, ghar walon ko batayen, talab par walk karen. Doctor nicotine gum ya dawa mein madad kar sakta hai."),
]


def topic_answer(message):
    msg = message.lower()
    for keywords, answer in TOPICS:
        for kw in keywords:
            if kw in msg:
                return answer
    return None

DISCLAIMER = "Ye sirf maloomat hai, diagnosis nahi. Apne doctor se zaroor mashwara karen."


def load_tests():
    return json.loads(REF_FILE.read_text(encoding="utf-8"))["tests"]


def detect_test_value(message, tests):
    """Sawal mein se test aur value pakro. Na mile to (None, None)."""
    msg = message.lower()
    candidates = []
    for t in tests:
        names = [a.lower() for a in t["aliases"]] + COLLOQUIAL.get(t["id"], [])
        for name in names:
            if re.search(r"(?<![a-z])" + re.escape(name) + r"(?![a-z])", msg):
                candidates.append((len(name), t))
                break
    if not candidates:
        return None, None
    # Sab se lamba naam jeetay (fasting sugar > sugar)
    test = max(candidates, key=lambda x: x[0])[1]
    # "sugar khali pait 132" — tartib ulti ho tab bhi fasting hi hai
    if "khali pait" in msg and test["id"] in ("random_glucose", "fasting_glucose"):
        for t in tests:
            if t["id"] == "fasting_glucose":
                test = t
                break
    num = re.search(r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)", msg)
    if not num:
        return test, None
    value = float(num.group(1).replace(",", ""))
    scale = test.get("scale_if_over")
    if scale and value > scale[0]:
        value *= scale[1]
    return test, value


def evaluate(test, value, sex=None):
    ranges = test["range"]
    lo, hi = ranges.get(sex) or ranges["default"]
    status = "low" if value < lo else "high" if value > hi else "normal"
    critical = (
        (status == "low" and test.get("critical_low") is not None
         and value <= test["critical_low"]) or
        (status == "high" and test.get("critical_high") is not None
         and value >= test["critical_high"])
    )
    return lo, hi, status, critical


def template_answer(test, value, lo, hi, status, critical):
    """Tayyar, hamesha-sahi jawab — safety fallback."""
    if status == "normal":
        body = (f"Aap ki {test['name']} {value:g} {test['unit']} hai, ye normal range "
                f"({lo:g} se {hi:g} {test['unit']}) ke andar hai, pareshani ki baat nahi. "
                f"{test['what']}")
    else:
        body = (f"Aap ki {test['name']} {value:g} {test['unit']} hai, normal range "
                f"{lo:g} se {hi:g} {test['unit']} hai. {test[status]}")
        if test.get("ask_doctor"):
            body += " Doctor se ye poochain: " + " ".join(test["ask_doctor"])
    if critical:
        body += " 🚨 Ye value khatarnak hadd tak hai — doctor se FORAN rabta karen, intezar na karen."
    return body + " " + DISCLAIMER


def safety_check(model_text, test, value, status):
    """Model ke jawab mein ghalat number ya ulta status to nahi?"""
    text = model_text.lower()
    # Jawab mein jo numbers hain, un mein sahi value hona chahiye
    numbers = [float(n.replace(",", "")) for n in
               re.findall(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?", text)]
    if numbers and not any(abs(n - value) < 0.01 for n in numbers):
        return False
    # Ulta status: zyada ko kam kehna ya kam ko zyada (khatarnak)
    if status == "high" and ("sugar kam hai" in text or "value kam hai" in text):
        return False
    if status == "low" and ("sugar zyada hai" in text or "value zyada hai" in text):
        return False
    if status == "normal" and ("pareshani ki baat hai" in text):
        return False
    return True


def rule_answer(message, tests, sex=None):
    """Rules se jawab banao. Wapis: (jawab, facts) — facts model ke liye."""
    clean = message.strip().lower().rstrip("!.?")
    if clean in GREETINGS:
        return GREETINGS[clean], None

    # Emergency sab se pehle — BP ya koi value ho tab bhi seene ka dard
    # ghayab nahi hona chahiye.
    msg = message.lower()
    if ("seene" in msg or "seena" in msg or "chest" in msg) and \
            any(w in msg for w in ["dard", "dabao", "pain", "bhari"]):
        return ("🚨 Seene ka dard kabhi halka na len. Agar dard dabao jaisa hai, "
                "baayein baazu ya jabray tak jata hai, pasina aata hai ya saans "
                "phoolta hai to FORAN hospital jayen, ye dil ka masla ho sakta hai. "
                "Intezar na karen."), None

    bp = bp_answer(message)
    if bp:
        return bp, None

    test, value = detect_test_value(message, tests)
    if test is None:
        topic = topic_answer(message)
        if topic:
            return topic, None
        return None, None  # aam sawal — model jawab dega
    if value is None:
        lo, hi = test["range"]["default"]
        return (f"{test['what']} Is ki normal range {lo:g} se {hi:g} {test['unit']} hai. "
                f"Agar aap apni value bataen to mein bata dunga ke woh kam hai, "
                f"normal hai ya zyada."), None

    lo, hi, status, critical = evaluate(test, value, sex)
    facts = {"test": test, "value": value, "lo": lo, "hi": hi,
             "status": status, "critical": critical}
    return template_answer(test, value, lo, hi, status, critical), facts


def test_rules():
    tests = load_tests()
    cases = [
        ("Meri sugar 250 hai, kya karun?", "high"),
        ("Meri fasting sugar 95 hai", "normal"),
        ("Hb 11.2 hai", "low"),
        ("platelets 32000 hain", "low"),
        ("Vitamin D 14 hai", "low"),
        ("hello", None),
        ("meri spine mai dard horaha hai", None),
        ("neend nhi ati", None),
        ("mera bp 120 hai", None),
    ]
    for msg, expected in cases:
        ans, facts = rule_answer(msg, tests)
        status = facts["status"] if facts else None
        mark = "PASS" if status == expected else "FAIL"
        print(f"{mark} | {msg!r} -> status={status}")
        if ans:
            print(f"     {ans[:110]}...")
    # Safety check: model ka ulta jawab rukna chahiye
    test = [t for t in tests if t["id"] == "random_glucose"][0]
    bad = "Aap ki Random Blood Sugar 42 mg/dL hai. Sugar kam hai."
    assert not safety_check(bad, test, 250, "high")
    good = "Aap ki sugar 250 hai, ye zyada hai. Doctor se mashwara karen."
    assert safety_check(good, test, 250, "high")
    print("PASS | safety check ne ulta jawab rok diya")


def main():
    if "--test-rules" in sys.argv:
        test_rules()
        return

    import torch
    from model import SehatGPT, Config
    from tokenizer import BPETokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BPETokenizer.load(ROOT / "data" / "vocab.json")
    ckpt = torch.load(ROOT / "sehat_gpt.pt", map_location=device)
    config = Config()
    for k, v in ckpt["config"].items():
        setattr(config, k, v)
    model = SehatGPT(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tests = load_tests()
    try:
        from retrieval import Retriever
        retriever = Retriever.load()
        print(f"Knowledge base: {len(retriever.pairs):,} NIH sawal-jawab tayyar")
    except Exception as e:
        retriever = None
        print(f"Knowledge base load nahi hui ({e}) — sirf rules + model chalega")

    print(f"Sehat AI tayyar hai (model step {ckpt['step']}, "
          f"val loss {ckpt['val_loss']:.3f}) — rules + apna model.")
    print("Sawal likho (band karne ke liye 'exit'):\n")

    while True:
        sawal = input("Tum: ").strip()
        if sawal.lower() in ("exit", "quit", "band"):
            print("Allah Hafiz. Sehat ka khayal rakhen.")
            break
        if not sawal:
            continue

        rule_ans, facts = rule_answer(sawal, tests)

        if facts is not None:
            # Value wala sawal: rules ka jawab hi final hai (accuracy pakki).
            # Model ko sirf tab use karo jab woh safety check pass kare.
            t, v = facts["test"], facts["value"]
            prefix = (f"Sawal: {sawal}\nJawab: Aap ki {t['name']} {v:g} {t['unit']} hai, "
                      f"normal range {facts['lo']:g} se {facts['hi']:g} {t['unit']} hai.")
            ids = torch.tensor([tok.encode(prefix)], dtype=torch.long, device=device)
            out = model.generate(ids, max_new_tokens=110, temperature=0.6, top_k=30)
            model_ans = tok.decode(out[0].tolist()).split("Jawab:", 1)[-1] \
                          .split("Sawal:")[0].strip()
            if safety_check(model_ans, t, v, facts["status"]) and not facts["critical"]:
                jawab = model_ans
                if DISCLAIMER not in jawab:
                    jawab += " " + DISCLAIMER
            else:
                jawab = rule_ans
            print(f"\nSehat AI: {jawab}\n")
        elif rule_ans is not None:
            print(f"\nSehat AI: {rule_ans}\n")
        elif retriever is not None and (hits := retriever.search(sawal, top_k=1)) \
                and hits[0][0] >= 0.35:
            # MedQuAD (NIH) knowledge base se jawab — ghuma kar poochne par bhi
            score, pair = hits[0]
            jawab = pair["answer"]
            if len(jawab) > 900:
                jawab = jawab[:900].rsplit(". ", 1)[0] + "."
            print(f"\nSehat AI: {jawab}\n"
                  f"(Source: NIH MedlinePlus — {pair['focus']}. "
                  f"Ye maloomat hai, diagnosis nahi; apne doctor se mashwara karen.)\n")
        else:
            # Aam sawal: model jawab de, lekin bani hui report value rok do
            prompt = f"Sawal: {sawal}\nJawab:"
            ids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
            out = model.generate(ids, max_new_tokens=110, temperature=0.7, top_k=40)
            jawab = tok.decode(out[0].tolist()).split("Jawab:", 1)[-1] \
                       .split("Sawal:")[0].strip()
            if re.search(r"aap ki .{0,40}\d+(\.\d+)?\s*(mg|g|ng|pg|u|mmol|%)", jawab.lower()):
                jawab = ("Maaf karen, ye sawal meri samajh se bahar hai. "
                         "Report ki koi value bataen to mein samjha dunga, "
                         "warna apne doctor se mashwara karen.")
            print(f"\nSehat AI: {jawab}\n")


if __name__ == "__main__":
    main()

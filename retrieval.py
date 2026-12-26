#!/usr/bin/env python3
"""
Retrieval engine scratch se (TF-IDF + cosine similarity).

Kaam: user ghuma kar sawal poochay, engine knowledge base mein se
sab se milta-julta sawal dhoond kar us ka jawab deta hai.
Alfaaz mukhtalif hon tab bhi — kyunke ye lafz-ba-lafz nahi,
mafhoom ke aham alfaaz (keywords) par match karta hai.

Roman Urdu sawal ke liye dictionary hai: dard -> pain, bukhar -> fever...
"""
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).parent
KNOWLEDGE = ROOT / "data" / "knowledge.json"

STOPWORDS = set("""
the a an and or of to in is are was were be been being what how why when
where which who whom this that these those i you he she it we they my your
his her its our their me him them us do does did done have has had having
can could should would may might must shall will just very so too also
about into over under again further then once here there all any both each
few more most other some such no nor not only own same than as at by for
with from on off up down out if but
""".split())

# Roman Urdu -> English medical alfaaz
URDU_TO_ENGLISH = {
    "dard": "pain", "bukhar": "fever", "kamar": "back", "spine": "back spine",
    "reedh": "spine back", "gardan": "neck", "ghutna": "knee", "ghutno": "knee",
    "jor": "joint", "joron": "joints", "sar": "head", "pait": "stomach abdomen",
    "seena": "chest", "seene": "chest", "dil": "heart", "saans": "breathing breath",
    "khansi": "cough", "neend": "sleep insomnia", "thakan": "fatigue tired",
    "wazan": "weight", "baal": "hair", "jild": "skin", "aankh": "eye",
    "aankhon": "eyes", "kaan": "ear", "naak": "nose", "gala": "throat",
    "munh": "mouth", "daant": "teeth tooth", "khoon": "blood", "sugar": "blood sugar glucose diabetes",
    "bp": "blood pressure", "gurda": "kidney", "gurday": "kidney", "jigar": "liver",
    "phephray": "lungs", "haddi": "bone", "pathay": "muscle", "ulti": "vomiting nausea",
    "dast": "diarrhea", "qabz": "constipation", "jalan": "burning heartburn",
    "acidity": "heartburn acid reflux", "gas": "gas bloating", "soojan": "swelling",
    "khujli": "itching", "daanay": "rash", "zakham": "wound", "chot": "injury",
    "peshab": "urine urination", "bhook": "appetite", "pyaas": "thirst",
    "chakkar": "dizziness vertigo", "kamzori": "weakness", "sunn": "numbness",
    "tension": "stress anxiety", "udaas": "depression sad", "ghabrahat": "anxiety panic",
    "bacha": "child children", "bachay": "child children", "hamal": "pregnancy pregnant",
    "dawa": "medicine drug treatment", "ilaaj": "treatment", "bemari": "disease illness",
    "alamat": "symptoms", "wajah": "causes", "test": "test diagnosis",
    "bachao": "prevention prevent", "bachna": "prevention prevent",
    "report": "test results", "khana": "diet food eat", "khurak": "diet nutrition",
    "exercise": "exercise physical activity", "walk": "walking exercise",
    "smoking": "smoking tobacco", "cigarette": "smoking tobacco",
    "allergy": "allergy allergic", "asthma": "asthma", "dama": "asthma",
    "thyroid": "thyroid", "cholesterol": "cholesterol", "platelets": "platelet",
    "hemoglobin": "hemoglobin anemia", "hb": "hemoglobin anemia",
    "vitamin": "vitamin deficiency", "iron": "iron anemia",
    "cancer": "cancer", "tumor": "tumor", "pathri": "stones kidney stones",
    "bawaseer": "hemorrhoids", "hepatitis": "hepatitis", "dengue": "dengue",
    "malaria": "malaria", "tb": "tuberculosis", "faalij": "stroke",
    "dharkan": "heartbeat palpitations", "pasina": "sweating",
    "matli": "nausea", "hath": "hand", "paon": "foot feet", "tang": "leg",
    "baazu": "arm", "kandha": "shoulder", "unngli": "finger",
    "zyada": "", "kam": "", "hai": "", "hain": "", "mera": "", "meri": "",
    "gir": "loss", "girna": "loss", "girte": "loss", "girrahe": "loss",
    "dabao": "pressure", "mehsoos": "", "hota": "", "lagta": "",
    "mujhe": "", "kya": "", "kyun": "causes", "kaise": "how", "karun": "",
    "chahiye": "", "hota": "", "hoti": "", "raha": "", "rahi": "",
    "bohat": "", "bohut": "", "bhi": "", "aur": "", "nahi": "not",
    "nhi": "not", "se": "", "ko": "", "ka": "", "ki": "", "ke": "",
    "mein": "", "mai": "", "par": "", "wala": "", "wali": "",
}


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


def translate_query(message):
    """Roman Urdu sawal ko English keywords mein badlo."""
    words = re.findall(r"[a-z]+", message.lower())
    english = []
    for w in words:
        if w in URDU_TO_ENGLISH:
            english.extend(URDU_TO_ENGLISH[w].split())
        else:
            english.append(w)
    return " ".join(english)


class Retriever:
    def __init__(self, pairs):
        self.pairs = pairs
        self.doc_freq = Counter()
        self.doc_tokens = []
        for p in pairs:
            text = f"{p['focus']} {p['focus']} {p['question']}"
            toks = tokenize(text)
            self.doc_tokens.append(Counter(toks))
            for t in set(toks):
                self.doc_freq[t] += 1
        n = len(pairs)
        self.idf = {t: math.log((n + 1) / (df + 1)) + 1
                    for t, df in self.doc_freq.items()}
        # Inverted index: token -> doc ids (tez search ke liye)
        self.index = defaultdict(list)
        for i, counter in enumerate(self.doc_tokens):
            for t in counter:
                self.index[t].append(i)
        self.doc_norms = []
        for counter in self.doc_tokens:
            norm = math.sqrt(sum((c * self.idf.get(t, 1)) ** 2
                                 for t, c in counter.items()))
            self.doc_norms.append(norm or 1.0)

    @classmethod
    def load(cls):
        pairs = json.loads(KNOWLEDGE.read_text(encoding="utf-8"))
        return cls(pairs)

    def search(self, message, top_k=3):
        query = translate_query(message)
        q_tokens = Counter(tokenize(query))
        if not q_tokens:
            return []
        q_vec = {t: c * self.idf.get(t, 0) for t, c in q_tokens.items()
                 if t in self.idf}
        if not q_vec:
            return []
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scores = defaultdict(float)
        for t, qv in q_vec.items():
            for doc_id in self.index.get(t, []):
                tf = self.doc_tokens[doc_id][t]
                scores[doc_id] += qv * tf * self.idf[t]

        ranked = sorted(
            ((score / (q_norm * self.doc_norms[i]), i)
             for i, score in scores.items()),
            reverse=True)[:top_k]
        return [(score, self.pairs[i]) for score, i in ranked]


if __name__ == "__main__":
    import time
    t0 = time.time()
    r = Retriever.load()
    print(f"Knowledge base: {len(r.pairs):,} sawal-jawab "
          f"(index {time.time()-t0:.1f}s mein tayyar)")
    tests = [
        "meri spine mai dard horaha hai",
        "kamar ke neeche bohat dard hai, tang tak jata hai",
        "mujhe neend nahi aati raat ko",
        "sugar ki bemari ki alamat kya hain",
        "What are the symptoms of diabetes?",
        "baal bohat gir rahe hain wajah kya hai",
        "seene mein dabao mehsoos hota hai",
        "gurday ki pathri ka ilaaj",
    ]
    for q in tests:
        results = r.search(q, top_k=1)
        print(f"\nSawal: {q}")
        if results:
            score, p = results[0]
            print(f"  Match ({score:.2f}): [{p['focus']}] {p['question']}")
            print(f"  Jawab: {p['answer'][:160]}...")
        else:
            print("  Koi match nahi mila")

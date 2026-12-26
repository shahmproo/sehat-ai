# Sehat AI — Roman Urdu Lab Report Explainer

Sehat AI explains lab reports and common health questions in easy Roman Urdu, for people who struggle with English medical reports.

**Built from scratch — no LLM API, no downloaded model.**

- A small transformer language model written and trained from scratch (PyTorch, trained on Google Colab) — see `model.py`, `tokenizer.py`, `train.py`
- A rule engine that owns every number: test values, low/normal/high status, and critical-value warnings never come from the model — see `sehat_chat.py`
- A from-scratch TF-IDF retrieval system over [MedQuAD](https://github.com/abachaa/MedQuAD) (NIH, CC BY 4.0) so paraphrased questions still get grounded answers — see `retrieval.py`, `build_knowledge.py`
- Curated Roman Urdu explanations for common tests and symptoms

**Safety first:** no diagnosis, no medicine advice, disclaimer and critical-value warnings always on. Patient data never leaves the user's machine.

**Status:** working prototype — hybrid chat (rule engine + retrieval + own model), automated safety tests passing (`tests/test_questions.py`).

## Run

```bash
pip install -r requirements.txt
python sehat_chat.py            # hybrid chat (needs trained sehat_gpt.pt)
python sehat_chat.py --test-rules   # rule engine tests, no model needed
```

The trained model file (`sehat_gpt.pt`) and generated data (`data/corpus.txt`, `data/knowledge.json`) are not in this repo — regenerate the corpus with `generate_corpus.py`, build the knowledge base with `build_knowledge.py`, and train with `train.py`.

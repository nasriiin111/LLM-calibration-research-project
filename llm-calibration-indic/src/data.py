"""Parallel multiple-choice data. Belebele (reading comprehension, parallel across languages)
gives the SAME questions in English, Hindi and Malayalam, so language is the only thing that changes."""
import json, os, random

LANGS = {"en": "eng_Latn", "hi": "hin_Deva", "ml": "mal_Mlym"}


def _row(r):
    return dict(id=f"{r['link']}#{r['question_number']}", passage=r["flores_passage"], question=r["question"],
                options=[r[f"mc_answer{i}"] for i in range(1, 5)], answer=int(r["correct_answer_num"]) - 1)


def _load_one(code, local_dir=None):
    if local_dir:  # e.g. files from the Belebele GitHub release: <dir>/eng_Latn.jsonl
        with open(os.path.join(local_dir, f"{code}.jsonl"), encoding="utf-8") as f:
            return [_row(json.loads(l)) for l in f if l.strip()]
    from datasets import load_dataset
    try:
        ds = load_dataset("facebook/belebele", split=code)
    except Exception:
        ds = load_dataset("facebook/belebele", code, split="test")
    return [_row(r) for r in ds]


def load_parallel(langs, n=None, seed=0, local_dir=None):
    data = {l: {q["id"]: q for q in _load_one(LANGS[l], local_dir)} for l in langs}
    ids = sorted(set.intersection(*[set(d) for d in data.values()]))
    if len(ids) < 50:
        raise RuntimeError(f"Only {len(ids)} questions aligned across languages. Check the Belebele field names "
                           "('link', 'question_number') in src/data.py:_row.")
    random.Random(seed).shuffle(ids)
    ids = ids[:n] if n else ids
    return {l: [{**data[l][i], "lang": l} for i in ids] for l in langs}


def load_mock(langs, n=300, seed=0):
    rng = random.Random(seed)
    ans = [rng.randrange(4) for _ in range(n)]
    return {l: [dict(id=f"mock{i}", passage="", question="", options=[""] * 4, answer=ans[i], lang=l) for i in range(n)] for l in langs}

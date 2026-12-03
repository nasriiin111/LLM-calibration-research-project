"""Collect per-question answer probabilities. Resumable: re-run the same command to continue.
Examples:
  python src/run_eval.py --backend hf --model Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct --n 300
  python src/run_eval.py --backend ollama --model llama3.2:3b --n 300
  python src/run_eval.py --backend mock --model mockA,mockB --n 300      # pipeline test only
"""
import argparse, json, os, gc
from data import load_parallel, load_mock
from backends import HFBackend, OllamaBackend, MockBackend

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required=True, choices=["hf", "ollama", "ollama-samples", "mock"])
ap.add_argument("--model", required=True, help="comma-separated model names")
ap.add_argument("--langs", default="en,hi,ml")
ap.add_argument("--n", type=int, default=300, help="questions per language (same questions in every language)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--k", type=int, default=10, help="samples per question for ollama-samples")
ap.add_argument("--belebele-dir", default=None)
ap.add_argument("--out", default="results/preds.jsonl")
a = ap.parse_args()

langs = a.langs.split(",")
data = load_mock(langs, a.n, a.seed) if a.backend == "mock" else load_parallel(langs, a.n, a.seed, a.belebele_dir)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
done = set()
if os.path.exists(a.out):
    for l in open(a.out, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); done.add((r["model"], r["lang"], r["id"]))

for name in a.model.split(","):
    be = {"hf": lambda: HFBackend(name), "ollama": lambda: OllamaBackend(name), "ollama-samples": lambda: OllamaBackend(name, "samples", a.k),
          "mock": lambda: MockBackend(name)}[a.backend]()
    with open(a.out, "a", encoding="utf-8") as f:
        for l in langs:
            for i, q in enumerate(data[l]):
                if (name, l, q["id"]) in done:
                    continue
                p, ntok = be.probs(q)
                f.write(json.dumps(dict(model=name, backend=a.backend, lang=l, id=q["id"], answer=q["answer"], probs=[float(x) for x in p], n_tokens=ntok)) + "\n")
                f.flush()
                if (i + 1) % 25 == 0:
                    print(f"{name} {l} {i + 1}/{len(data[l])}", flush=True)
    del be; gc.collect()
print("done ->", a.out)

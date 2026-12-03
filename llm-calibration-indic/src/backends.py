"""Ways to get P(A), P(B), P(C), P(D) from a language model. Same English instruction in every
language; only the passage/question/options change language."""
import json, hashlib, urllib.request
import numpy as np

LETTERS = "ABCD"


def build_prompt(q):
    opts = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, q["options"]))
    return ("Read the passage and answer the multiple-choice question.\n\n"
            f"Passage: {q['passage']}\n\nQuestion: {q['question']}\n{opts}\n\n"
            "Answer with a single letter (A, B, C, or D).")


def _norm(lp):
    lp = np.asarray(lp, float)
    if not np.isfinite(lp.max()):
        return np.full(4, 0.25)
    p = np.exp(lp - lp.max())
    return p / p.sum()


class HFBackend:
    """Exact next-token probabilities from a Hugging Face causal LM (best for calibration studies)."""
    def __init__(self, model):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.m = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto", device_map="auto").eval()
        self.has_chat = bool(getattr(self.tok, "chat_template", None))
        self.ids = []
        for L in LETTERS:
            s = set()
            for v in (L, " " + L):
                t = self.tok.encode(v, add_special_tokens=False)
                if t:
                    s.add(t[-1])
            self.ids.append(sorted(s))

    def probs(self, q):
        prompt = build_prompt(q)
        text = (self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
                if self.has_chat else prompt + "\nAnswer:")
        enc = self.tok(text, return_tensors="pt", add_special_tokens=not self.has_chat).to(self.m.device)
        with self.torch.no_grad():
            logits = self.m(**enc).logits[0, -1].float()
        lp = self.torch.log_softmax(logits, -1)
        per = [self.torch.logsumexp(lp[i], 0).item() for i in self.ids]
        return _norm(per), int(enc["input_ids"].shape[1])


class OllamaBackend:
    """mode='logprobs': token log-probabilities (needs an Ollama version that supports them).
       mode='samples' : confidence = vote share over k samples (works anywhere, but coarse)."""
    def __init__(self, model, mode="logprobs", k=10, host="http://localhost:11434"):
        self.model, self.mode, self.k, self.host = model, mode, k, host

    def _chat(self, prompt, **extra):
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "stream": False, **extra}
        req = urllib.request.Request(self.host + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=900))

    def probs(self, q):
        prompt = build_prompt(q)
        if self.mode == "logprobs":
            r = self._chat(prompt, logprobs=True, top_logprobs=20, options={"temperature": 0, "num_predict": 1})
            lps = r.get("logprobs")
            if not lps:
                raise RuntimeError("This Ollama server returned no logprobs. Update Ollama, or use --backend ollama-samples or --backend hf.")
            per = [-np.inf] * 4
            for t in (lps[0].get("top_logprobs") or [lps[0]]):
                tok = t["token"].strip().upper()
                if tok in LETTERS:
                    i = LETTERS.index(tok)
                    per[i] = np.logaddexp(per[i], t["logprob"])
            return _norm(per), r.get("prompt_eval_count")
        counts = np.zeros(4)
        for _ in range(self.k):
            r = self._chat(prompt, options={"temperature": 1.0, "num_predict": 4})
            for ch in r["message"]["content"].strip().upper():
                if ch in LETTERS:
                    counts[LETTERS.index(ch)] += 1
                    break
        return (counts + 0.5) / (counts.sum() + 2.0), r.get("prompt_eval_count")


class MockBackend:
    """SIMULATED model for testing the pipeline only. Never use its output as a result."""
    ABIL = {"en": 2.2, "hi": 1.5, "ml": 0.7}
    SHARP = {"en": 1.0, "hi": 1.2, "ml": 1.6}
    TOK = {"en": 100, "hi": 180, "ml": 350}

    def __init__(self, name):
        self.name, self.shift = name, (0.0 if name.endswith("A") else 0.4)

    def probs(self, q):
        h = lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 2**32
        d = np.random.default_rng(h(q["id"])).normal()
        rng = np.random.default_rng(h(f"{q['id']}|{q['lang']}|{self.name}"))
        z = rng.normal(0, 1, 4)
        z[q["answer"]] += self.ABIL[q["lang"]] + self.shift - 0.8 * d
        z *= self.SHARP[q["lang"]]
        return _norm(z), self.TOK[q["lang"]]

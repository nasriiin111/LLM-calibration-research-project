"""Analysis: do LLMs know when they don't know in English vs Hindi vs Malayalam?
Writes results/summary.json and figures/*.png. All hypotheses and decision rules are fixed here, in advance.
  python src/analyze.py [--preds results/preds.jsonl]
"""
import json, argparse
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.stats import rankdata
from scipy.optimize import minimize_scalar

LANGS = ["en", "hi", "ml"]
NAME = {"en": "English", "hi": "Hindi", "ml": "Malayalam"}
ALPHA, B, R, TOL = 0.10, 2000, 200, 0.02
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "legend.fontsize": 7})


# ---------------- metrics ----------------
def cc(P, y):
    return P.max(1), (P.argmax(1) == y).astype(float)


def ece(conf, corr, bins=15):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return e


def auroc(conf, corr):
    pos = corr == 1
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(conf)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def risk_coverage(conf, corr):
    o = np.argsort(-conf, kind="stable")
    n = len(conf)
    return np.arange(1, n + 1) / n, np.cumsum(1 - corr[o]) / np.arange(1, n + 1)


def metrics(P, y):
    conf, corr = cc(P, y)
    cov, risk = risk_coverage(conf, corr)
    oh = np.eye(4)[y]
    k = max(1, int(round(0.8 * len(y))))
    return dict(acc=corr.mean(), conf=conf.mean(), gap=conf.mean() - corr.mean(), ece=ece(conf, corr),
                brier=((P - oh) ** 2).sum(1).mean(), nll=-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean(),
                auroc=auroc(conf, corr), aurc=risk.mean(), sel80=1 - risk[k - 1])


# ---------------- conformal + temperature scaling ----------------
def lac_scores(P, y):
    return 1 - P[np.arange(len(y)), y]


def aps_scores(P, y, rng):
    o = np.argsort(-P, 1); sP = np.take_along_axis(P, o, 1); cum = np.cumsum(sP, 1)
    r = np.argmax(o == y[:, None], 1); u = rng.random(len(y))
    return cum[np.arange(len(y)), r] - u * sP[np.arange(len(y)), r]


def qhat(s, alpha):
    n = len(s); k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else np.sort(s)[k - 1]


def sets(P, q, method, rng):
    if method == "LAC":
        return P >= 1 - q
    o = np.argsort(-P, 1); sP = np.take_along_axis(P, o, 1); cum = np.cumsum(sP, 1)
    inc = (cum - rng.random(len(P))[:, None] * sP) <= q
    S = np.zeros_like(P, dtype=bool); np.put_along_axis(S, o, inc, 1)
    return S


def fit_T(P, y):
    lp = np.log(np.clip(P, 1e-12, 1))

    def nll(T):
        z = lp / T; z = z - z.max(1, keepdims=True)
        return -(z - np.log(np.exp(z).sum(1, keepdims=True)))[np.arange(len(y)), y].mean()
    return minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x


def apply_T(P, T):
    z = np.log(np.clip(P, 1e-12, 1)) / T; z -= z.max(1, keepdims=True); p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def ci(a):
    return [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]


def analyse_model(P, y, tokens, rng):
    N = len(y["en"])
    M = {l: {k: float(v) for k, v in metrics(P[l], y[l]).items()} for l in LANGS}
    # paired bootstrap over questions (same questions in every language)
    keys = ["acc", "gap", "ece", "auroc", "aurc"]
    bs = {l: {k: np.empty(B) for k in keys} for l in LANGS}
    for b in range(B):
        idx = rng.integers(0, N, N)
        for l in LANGS:
            m = metrics(P[l][idx], y[l][idx])
            for k in keys:
                bs[l][k][b] = m[k]
    CI = {l: {k: ci(bs[l][k]) for k in keys} for l in LANGS}
    DIFF = {l: {k: [float(np.nanmean(bs[l][k] - bs["en"][k]))] + ci(bs[l][k] - bs["en"][k]) for k in keys} for l in ["hi", "ml"]}
    # conformal transfer and temperature-scaling transfer over random cal/test splits
    cf = {m: {l: {"in": [], "en": []} for l in LANGS} for m in ["LAC", "APS"]}
    ts = {l: {"none": [], "in": [], "en": []} for l in LANGS}
    for _ in range(R):
        perm = rng.permutation(N); cal, te = perm[: N // 2], perm[N // 2:]
        T_en = fit_T(P["en"][cal], y["en"][cal])
        for l in LANGS:
            Pt, yt = P[l][te], y[l][te]
            T_in = fit_T(P[l][cal], y[l][cal])
            ts[l]["none"].append(ece(*cc(Pt, yt)))
            ts[l]["in"].append(ece(*cc(apply_T(Pt, T_in), yt)))
            ts[l]["en"].append(ece(*cc(apply_T(Pt, T_en), yt)))
            for src, Pc, yc in [("in", P[l][cal], y[l][cal]), ("en", P["en"][cal], y["en"][cal])]:
                for meth in ["LAC", "APS"]:
                    sc = lac_scores(Pc, yc) if meth == "LAC" else aps_scores(Pc, yc, rng)
                    S = sets(Pt, qhat(sc, ALPHA), meth, rng)
                    cf[meth][l][src].append((S[np.arange(len(yt)), yt].mean(), S.sum(1).mean()))
    CF = {m: {l: {s: [float(np.mean([c for c, _ in v])), float(np.mean([z for _, z in v])), float(np.std([c for c, _ in v]) / np.sqrt(R))]
                   for s, v in d.items()} for l, d in dd.items()} for m, dd in cf.items()}
    TS = {l: {k: float(np.mean(v)) for k, v in d.items()} for l, d in ts.items()}
    # pre-specified hypotheses and decision rules
    d_ml = DIFF["ml"]
    V = {
        "H1": dict(ok=bool(d_ml["acc"][2] < 0), val=d_ml["acc"], rule="CI of paired accuracy difference (Malayalam - English) lies below 0"),
        "H2": dict(ok=bool(d_ml["gap"][1] > 0), val=d_ml["gap"], rule="CI of overconfidence-gap difference (Malayalam - English) lies above 0"),
        "H3": dict(ok=bool(np.isfinite(d_ml["auroc"][2]) and d_ml["auroc"][2] < 0), val=d_ml["auroc"], rule="CI of AUROC difference (Malayalam - English) lies below 0"),
        "H4": dict(ok=bool(CF["LAC"]["ml"]["en"][0] < (1 - ALPHA) - TOL), val=CF["LAC"]["ml"]["en"][:2],
                   rule=f"mean coverage of English-calibrated LAC sets on Malayalam < {1 - ALPHA - TOL:.2f}"),
    }
    return dict(N=N, metrics=M, ci=CI, diff=DIFF, conformal=CF, ts=TS, tokens=tokens, verdicts=V)


# ---------------- figures ----------------
def box(ax, x, y, w, h, t, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.5)


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, lw=1.2, color="#444"))


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 3.1)); ax.set_xlim(0, 12); ax.set_ylim(0, 5); ax.axis("off")
    box(ax, 0.1, 3.0, 2.6, 1.6, "Belebele questions\n(same questions in\nEnglish, Hindi,\nMalayalam)", "#fff4e0", "#b36b00")
    box(ax, 3.4, 3.0, 2.6, 1.6, "Identical English\ninstruction + passage,\nquestion, options A-D", "#fff4e0", "#b36b00")
    box(ax, 6.7, 3.0, 2.6, 1.6, "Open LLMs\n(next-token probability\nof A / B / C / D)", "#e6f4ea", "#2e7d32")
    box(ax, 10.0, 3.0, 1.9, 1.6, "Answer\nprobabilities\nper question", "#e8f0fe", "#3b5998")
    for a, b in [(2.7, 3.4), (6.0, 6.7), (9.3, 10.0)]:
        arrow(ax, (a, 3.8), (b, 3.8))
    box(ax, 0.1, 0.2, 2.8, 1.6, "Calibration\naccuracy, ECE, Brier,\noverconfidence gap", "#f3e8fd", "#6a1b9a")
    box(ax, 3.4, 0.2, 2.8, 1.6, "Selective prediction\nAUROC, risk-coverage", "#f3e8fd", "#6a1b9a")
    box(ax, 6.7, 0.2, 2.8, 1.6, "Conformal sets\ncalibrated in-language\nvs on English only", "#fde8e8", "#b3261e")
    box(ax, 10.0, 0.2, 1.9, 1.6, "Paired bootstrap\nH1-H4 verdicts", "#e6f4ea", "#2e7d32")
    arrow(ax, (10.95, 3.0), (10.95, 1.8))
    arrow(ax, (10.0, 1.0), (9.5, 1.0)); arrow(ax, (6.7, 1.0), (6.2, 1.0)); arrow(ax, (3.4, 1.0), (2.9, 1.0))
    fig.tight_layout(); fig.savefig("figures/fig1_pipeline.png", dpi=220); plt.close(fig)


def fig_reliability(models, S, P_all):
    fig, axes = plt.subplots(len(models), 3, figsize=(7.0, 2.35 * len(models)), squeeze=False)
    edges = np.linspace(0.25, 1, 9)
    for r, m in enumerate(models):
        for c, l in enumerate(LANGS):
            a = axes[r, c]; conf, corr = cc(*P_all[m][l])
            xs, ys, ns = [], [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                k = (conf > lo) & (conf <= hi) if lo > 0.25 else (conf >= lo) & (conf <= hi)
                if k.sum() >= 3:
                    xs.append(conf[k].mean()); ys.append(corr[k].mean()); ns.append(k.sum())
            a.plot([0.25, 1], [0.25, 1], "k:", lw=1)
            a.scatter(xs, ys, s=np.array(ns) / max(ns) * 60 + 8, color=f"C{c}", alpha=0.85)
            a.plot(xs, ys, color=f"C{c}", lw=1)
            a.set_xlim(0.2, 1.02); a.set_ylim(0, 1.02); a.grid(alpha=0.25)
            a.set_title(f"{m} | {NAME[l]} | ECE {S[m]['metrics'][l]['ece']:.2f}", fontsize=7.5)
            if r == len(models) - 1: a.set_xlabel("confidence")
            if c == 0: a.set_ylabel("accuracy")
    fig.tight_layout(); fig.savefig("figures/fig2_reliability.png", dpi=220); plt.close(fig)


def fig_riskcov(models, P_all):
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 3.0), squeeze=False)
    for a, m in zip(axes[0], models):
        for c, l in enumerate(LANGS):
            cov, risk = risk_coverage(*cc(*P_all[m][l]))
            a.plot(cov, risk, color=f"C{c}", label=NAME[l], lw=1.4)
        a.set_title(m, fontsize=8); a.set_xlabel("coverage (fraction answered)"); a.grid(alpha=0.25)
    axes[0, 0].set_ylabel("error rate on answered questions"); axes[0, 0].legend()
    fig.tight_layout(); fig.savefig("figures/fig3_riskcov.png", dpi=220); plt.close(fig)


def fig_conformal(models, S):
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 3.1), squeeze=False)
    w = 0.38
    for a, m in zip(axes[0], models):
        cf = S[m]["conformal"]["LAC"]
        x = np.arange(3)
        a.bar(x - w / 2, [cf[l]["in"][0] for l in LANGS], w, label="calibrated in-language", color="#4c78a8")
        a.bar(x + w / 2, [cf[l]["en"][0] for l in LANGS], w, label="calibrated on English", color="#e45756")
        a.axhline(1 - ALPHA, color="k", ls=":", lw=1); a.set_xticks(x); a.set_xticklabels([NAME[l] for l in LANGS])
        a.set_ylim(0, 1.05); a.set_title(m, fontsize=8)
    axes[0, 0].set_ylabel("coverage of LAC sets (target 0.90)"); axes[0, 0].legend(loc="lower left")
    fig.tight_layout(); fig.savefig("figures/fig4_conformal.png", dpi=220); plt.close(fig)


# ---------------- main ----------------
def main(path):
    by = {}
    backend = None
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line); backend = r["backend"]
            by.setdefault(r["model"], {}).setdefault(r["lang"], {})[r["id"]] = r
    models, S, P_all = [], {}, {}
    rng = np.random.default_rng(0)
    for m, d in by.items():
        if not all(l in d for l in LANGS):
            print(f"skipping {m}: missing languages"); continue
        ids = sorted(set.intersection(*[set(d[l]) for l in LANGS]))
        P = {l: np.array([d[l][i]["probs"] for i in ids]) for l in LANGS}
        y = {l: np.array([d[l][i]["answer"] for i in ids]) for l in LANGS}
        tok = {l: (float(np.mean([d[l][i]["n_tokens"] for i in ids if d[l][i].get("n_tokens")])) if any(d[l][i].get("n_tokens") for i in ids) else None) for l in LANGS}
        S[m] = analyse_model(P, y, tok, rng); P_all[m] = {l: (P[l], y[l]) for l in LANGS}; models.append(m)
        print(m, "N =", len(ids), {h: v["ok"] for h, v in S[m]["verdicts"].items()})
    json.dump(dict(backend=backend, models=models, params=dict(alpha=ALPHA, bootstrap=B, splits=R, tol=TOL), results=S),
              open("results/summary.json", "w"), indent=1, default=float)
    fig_pipeline(); fig_reliability(models, S, P_all); fig_riskcov(models, P_all); fig_conformal(models, S)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--preds", default="results/preds.jsonl"); main(ap.parse_args().preds)

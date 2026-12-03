"""Builds paper/llm_calibration_indic_paper.pdf from results/summary.json.
Every number is computed from the results file. If the results came from the simulated 'mock' backend,
the PDF is stamped SYNTHETIC on every page and must not be presented as a real result."""
import os, json
import matplotlib
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.platypus import BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

FD = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
for n, f in [("Serif", "DejaVuSerif.ttf"), ("Serif-B", "DejaVuSerif-Bold.ttf"), ("Serif-I", "DejaVuSerif-Italic.ttf"), ("Serif-BI", "DejaVuSerif-BoldItalic.ttf")]:
    pdfmetrics.registerFont(TTFont(n, os.path.join(FD, f)))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-B", italic="Serif-I", boldItalic="Serif-BI")

J = json.load(open("results/summary.json"))
MOCK = J["backend"] == "mock"
BACKEND_TXT = {"hf": "Hugging Face transformers (exact next-token probabilities)", "ollama": "Ollama (token log-probabilities)",
               "ollama-samples": "Ollama (confidence = vote share over repeated samples)", "mock": "SIMULATED model (pipeline test only)"}[J["backend"]]
MODELS, RES = J["models"], J["results"]
M = len(MODELS)
LANGS = ["en", "hi", "ml"]
NAME = {"en": "English", "hi": "Hindi", "ml": "Malayalam"}
N = RES[MODELS[0]]["N"]
ALPHA, TOL = J["params"]["alpha"], J["params"]["tol"]
f2 = lambda v: f"{v:.2f}"
f3 = lambda v: f"{v:.3f}"
sg = lambda v: f"{v:+.2f}"
rng_ = lambda c: f"[{c[0]:+.2f}, {c[1]:+.2f}]"
esc = lambda t: t.replace("&", "&amp;").replace("<", "&lt;")

base = dict(fontName="Serif", fontSize=9.6, leading=13.2, alignment=TA_JUSTIFY, spaceAfter=5)
S = {"title": ParagraphStyle("t", fontName="Serif-B", fontSize=16, leading=20, alignment=TA_CENTER, spaceAfter=6),
     "author": ParagraphStyle("a", fontName="Serif", fontSize=10, leading=13, alignment=TA_CENTER, spaceAfter=2),
     "body": ParagraphStyle("b", **base), "abs": ParagraphStyle("abs", **{**base, "fontSize": 9, "leading": 12.2, "leftIndent": 18, "rightIndent": 18}),
     "h1": ParagraphStyle("h1", fontName="Serif-B", fontSize=11.5, leading=14, spaceBefore=9, spaceAfter=4, keepWithNext=1),
     "h2": ParagraphStyle("h2", fontName="Serif-BI", fontSize=10, leading=13, spaceBefore=5, spaceAfter=3, keepWithNext=1),
     "cap": ParagraphStyle("c", fontName="Serif", fontSize=8.3, leading=10.8, alignment=TA_JUSTIFY, spaceBefore=3, spaceAfter=9),
     "ref": ParagraphStyle("r", fontName="Serif", fontSize=8.5, leading=11, leftIndent=14, firstLineIndent=-14, spaceAfter=2.5, alignment=TA_JUSTIFY),
     "warn": ParagraphStyle("w", fontName="Serif-B", fontSize=9, leading=12, textColor=colors.HexColor("#b3261e"), alignment=TA_CENTER, spaceAfter=6),
     "cell": ParagraphStyle("cell", fontName="Serif", fontSize=7.4, leading=9, alignment=TA_CENTER)}
P = lambda t, s="body": Paragraph(t, S[s])
W = A4[0] - 2 * 0.85 * inch


def fig(path, caption, width=1.0):
    im = Image(path); r = im.imageHeight / im.imageWidth
    im.drawWidth, im.drawHeight = W * width, W * width * r
    return KeepTogether([im, P(caption, "cap")])


def table(rows, caption, colw, wrap_cols=()):
    rows = [[Paragraph(str(c), S["cell"]) if (j in wrap_cols and i > 0) else c for j, c in enumerate(r)] for i, r in enumerate(rows)]
    t = Table(rows, colWidths=colw, repeatRows=1)
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "Serif", 7.4), ("FONT", (0, 0), (-1, 0), "Serif-B", 7.4), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.black), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return KeepTogether([P(caption, "cap"), t, Spacer(1, 8)])


# ---------- tables ----------
t_main = [["Model", "Language", "Acc.", "Mean conf.", "Gap", "ECE", "AUROC", "AURC", "Acc@80%", "Tokens"]]
for m in MODELS:
    for l in LANGS:
        x = RES[m]["metrics"][l]; tk = RES[m]["tokens"][l]
        t_main.append([m if l == "en" else "", NAME[l], f2(x["acc"]), f2(x["conf"]), sg(x["gap"]), f2(x["ece"]), f2(x["auroc"]), f2(x["aurc"]), f2(x["sel80"]), f"{tk:.0f}" if tk else "n/a"])

t_diff = [["Model", "Language vs English", "Accuracy diff.", "Gap diff.", "AUROC diff."]]
for m in MODELS:
    for l in ["hi", "ml"]:
        d = RES[m]["diff"][l]
        t_diff.append([m if l == "hi" else "", NAME[l]] + [f"{sg(d[k][0])} {rng_(d[k][1:])}" for k in ["acc", "gap", "auroc"]])

HTXT = {"H1": "Accuracy is lower in Malayalam than in English.",
        "H2": "The overconfidence gap (mean confidence minus accuracy) is larger in Malayalam than in English.",
        "H3": "Confidence separates correct from incorrect answers less well (lower AUROC) in Malayalam than in English.",
        "H4": f"A conformal threshold calibrated on English under-covers Malayalam (coverage of English-calibrated LAC sets below {1 - ALPHA - TOL:.2f})."}
t_h = [["", "Hypothesis"] + MODELS]
for h in ["H1", "H2", "H3", "H4"]:
    t_h.append([h, HTXT[h]] + ["supported" if RES[m]["verdicts"][h]["ok"] else "not supported" for m in MODELS])

t_cf = [["Model", "Language", "LAC in-lang.", "LAC from English", "APS in-lang.", "APS from English"]]
for m in MODELS:
    for l in LANGS:
        c = RES[m]["conformal"]
        t_cf.append([m if l == "en" else "", NAME[l]] + [f"{f2(c[k][l][s][0])} ({c[k][l][s][1]:.1f})" for k in ["LAC", "APS"] for s in ["in", "en"]])

t_ts = [["Model", "Language", "No scaling", "Scaled in-language", "Scaled on English"]]
for m in MODELS:
    for l in LANGS:
        x = RES[m]["ts"][l]
        t_ts.append([m if l == "en" else "", NAME[l], f3(x["none"]), f3(x["in"]), f3(x["en"])])


def cnt(h):
    return [m for m in MODELS if RES[m]["verdicts"][h]["ok"]]


def hsent(h):
    ok = cnt(h)
    return f"{h} was supported for {len(ok)} of {M} model{'s' if M > 1 else ''}" + (f" ({', '.join(ok)})" if 0 < len(ok) < M else "")


def per_model_par(m):
    r = RES[m]; x = r["metrics"]
    return (f"<b>{esc(m)}.</b> Accuracy was {f2(x['en']['acc'])} in English, {f2(x['hi']['acc'])} in Hindi and {f2(x['ml']['acc'])} in Malayalam. "
            f"Mean confidence minus accuracy was {sg(x['en']['gap'])}, {sg(x['hi']['gap'])} and {sg(x['ml']['gap'])}, and AUROC was {f2(x['en']['auroc'])}, {f2(x['hi']['auroc'])} and {f2(x['ml']['auroc'])} "
            f"(English, Hindi, Malayalam). Paired Malayalam-minus-English differences: accuracy {sg(r['diff']['ml']['acc'][0])} {rng_(r['diff']['ml']['acc'][1:])}, "
            f"overconfidence gap {sg(r['diff']['ml']['gap'][0])} {rng_(r['diff']['ml']['gap'][1:])}, AUROC {sg(r['diff']['ml']['auroc'][0])} {rng_(r['diff']['ml']['auroc'][1:])}.")


def cf_par(m):
    c = RES[m]["conformal"]["LAC"]
    return (f"<b>{esc(m)}.</b> With in-language calibration, LAC coverage on English, Hindi and Malayalam was {f2(c['en']['in'][0])}, {f2(c['hi']['in'][0])} and {f2(c['ml']['in'][0])} "
            f"(average set sizes {c['en']['in'][1]:.1f}, {c['hi']['in'][1]:.1f}, {c['ml']['in'][1]:.1f} of 4). Calibrating on English instead gave coverage {f2(c['hi']['en'][0])} on Hindi and "
            f"{f2(c['ml']['en'][0])} on Malayalam, with set sizes {c['hi']['en'][1]:.1f} and {c['ml']['en'][1]:.1f}.")


# ---------- story ----------
story = []
if MOCK:
    story += [P("SYNTHETIC DEMONSTRATION: every number in this document comes from a simulated model used to test the analysis pipeline. "
                "These are NOT experimental results and must not be presented as such.", "warn")]
story += [P("Do LLMs Know When They Don't Know? Confidence Calibration and Conformal Abstention Across English, Hindi and Malayalam", "title"),
          Spacer(1, 4), P("<b>Nasrin Sajeer</b>", "author"),
          P("Department of Artificial Intelligence and Machine Learning, Marian Engineering College, Trivandrum, Kerala, India", "author"), Spacer(1, 8)]

n_sup = {h: len(cnt(h)) for h in ["H1", "H2", "H3", "H4"]}
story += [P("<b>Abstract.</b> A language model that is wrong should ideally be less confident, so that users or downstream systems can abstain. "
            "We test whether this holds equally across languages. Using parallel multiple-choice reading-comprehension questions (Belebele) in English, Hindi and Malayalam, "
            f"we measure {M} open language model{'s' if M > 1 else ''} on {N} identical questions per language and evaluate accuracy, calibration error, the overconfidence gap, "
            "selective-prediction quality, and whether conformal prediction sets calibrated on English keep their coverage guarantee in Hindi and Malayalam. "
            f"Four hypotheses were fixed in advance with explicit decision rules. Across models, Malayalam accuracy was lower than English accuracy in {n_sup['H1']} of {M}, "
            f"the overconfidence gap was larger in {n_sup['H2']} of {M}, confidence discriminated correct from incorrect answers worse in {n_sup['H3']} of {M}, "
            f"and English-calibrated conformal sets under-covered Malayalam in {n_sup['H4']} of {M}. We report effect sizes with paired bootstrap confidence intervals and discuss limitations.", "abs"),
          P("<b>Keywords:</b> calibration, uncertainty, multilingual language models, Indic languages, conformal prediction, selective prediction", "abs"), Spacer(1, 4)]

story += [P("1. Introduction", "h1"),
          P("Language models are increasingly used in languages with far less training data than English. For them to be safe to deploy, accuracy alone is not enough: "
            "a system must also signal when it is likely to be wrong. This property, <i>calibration</i> [1, 2], determines whether a confidence score can be used to decide when to trust an answer, "
            "to abstain, or to hand off to a human. Prior work shows that large language models can be reasonably calibrated on multiple-choice questions [3, 4], "
            "but most such evidence is in English, and it is not obvious that it carries over to languages with different scripts and very different tokenisation costs [5, 6]."),
          P("This matters in practice. Hindi and Malayalam together are spoken by hundreds of millions of people. If a model is both less accurate <i>and</i> more overconfident in these languages, "
            "then a confidence threshold tuned on English would let too many wrong answers through. Conformal prediction [7, 8] offers a principled way to turn confidence scores into prediction sets with a coverage guarantee, "
            "including for multiple-choice questions with language models [9], but the guarantee requires calibration data that resemble the test data. We ask what happens when they do not."),
          P("<b>Research questions.</b> (RQ1) Is accuracy lower in Hindi and Malayalam than in English on identical questions? (RQ2) Are models more overconfident in these languages? "
            "(RQ3) Does confidence rank correct above incorrect answers equally well in all languages? (RQ4) Do conformal sets calibrated on English keep their coverage in other languages, "
            "and does in-language calibration restore it?"),
          P("<b>Contributions.</b> (i) A controlled comparison on parallel questions, so that language is the only thing that changes; (ii) pre-specified hypotheses and decision rules, "
            "with paired bootstrap intervals rather than point comparisons; (iii) a cross-lingual test of conformal coverage; (iv) a fully reproducible pipeline that regenerates every number in this paper.")]

story += [P("2. Related Work", "h1"),
          P("<b>Calibration of neural networks and language models.</b> Modern neural networks are often miscalibrated, and temperature scaling is a simple post-hoc fix [1]. "
            "Language models can express usable confidence on multiple-choice tasks when scored by token probability [3], verbalised confidence can also be elicited and evaluated [4], "
            "and calibration for question answering has been studied specifically [10]. <b>Multilingual evaluation.</b> Belebele provides parallel reading-comprehension questions across 122 language variants [11], "
            "enabling controlled cross-language comparison; tokenisation disparities between languages affect cost and fairness [5, 6]. "
            "<b>Conformal prediction.</b> Split conformal prediction gives finite-sample marginal coverage under exchangeability [7, 8], with common score functions LAC [12] and APS [13], "
            "and has been applied to multiple-choice question answering with language models [9]. Our study connects these threads by asking whether conformal calibration transfers across languages.")]

story += [P("3. Method", "h1"),
          fig("figures/fig1_pipeline.png", "<b>Figure 1.</b> Overview. The same questions, in three languages, are presented to each model with an identical English instruction; answer probabilities feed all analyses.", 0.95),
          P(f"<b>Data.</b> We use Belebele [11], a multiple-choice reading-comprehension benchmark whose questions are parallel across languages. We take the English (eng_Latn), Hindi (hin_Deva) and Malayalam (mal_Mlym) versions, "
            f"align them by question identifier, and sample {N} questions that are present in all three. Each question has four options. "
            + ("<b>(In this document the data are simulated.)</b> " if MOCK else "")),
          P(f"<b>Models and scoring.</b> Models evaluated: {', '.join(esc(m) for m in MODELS)}. Backend: {BACKEND_TXT}. "
            "The prompt is identical across languages: an English instruction, followed by the passage, question and options in the target language, ending with a request for a single letter. "
            "The confidence of an answer is the probability assigned to the chosen option after renormalising over the four option letters. No model is fine-tuned or adapted."),
          P("<b>Metrics.</b> Accuracy; mean confidence; <i>overconfidence gap</i> = mean confidence - accuracy; expected calibration error (ECE, 15 equal-width bins); Brier score; "
            "AUROC of confidence for predicting correctness (how well confidence ranks right above wrong); AURC (area under the risk-coverage curve, lower is better) and accuracy when answering only the 80% most confident questions."),
          P(f"<b>Conformal prediction.</b> We use the LAC and APS scores at <i>alpha</i> = {ALPHA:.2f} (target coverage {1 - ALPHA:.2f}). In each of 200 random splits, the questions are divided into a calibration half and a disjoint test half (same split indices in every language). "
            "<i>In-language</i> calibration computes the threshold on the calibration half in the test language; <i>from-English</i> calibration computes it on the English calibration half and applies it to the test language. "
            "We also compare temperature scaling fitted in-language versus on English."),
          P("<b>Statistics.</b> Because questions are parallel, we use a paired bootstrap over questions (2,000 resamples) and report 95% percentile intervals for Malayalam-minus-English and Hindi-minus-English differences. "
            "Conformal results are averaged over the 200 splits; those averages reflect split variability only.")]

story += [P("3.1 Pre-specified hypotheses and decision rules", "h2"),
          P("Hypotheses were written into the analysis code before any results were collected; verdicts are computed automatically. H1-H3 are supported for a model when the 95% interval of the paired Malayalam-minus-English difference excludes zero in the stated direction. "
            f"H4 is supported when mean coverage of English-calibrated LAC sets on Malayalam is below {1 - ALPHA - TOL:.2f}. Hindi is analysed identically but treated as secondary.")]

story += [P("4. Results", "h1"),
          P("4.1 Accuracy, calibration and selective prediction (RQ1-RQ3)", "h2"),
          table(t_main, f"<b>Table 1.</b> Per-language metrics on {N} parallel questions. Gap = mean confidence minus accuracy (positive = overconfident). AUROC: confidence as a predictor of correctness. "
                        "AURC: area under the risk-coverage curve (lower is better). Acc@80%: accuracy when answering only the 80% most confident questions. Tokens: mean prompt length (n/a if the backend does not report it).",
                [W * 0.17, W * 0.12, W * 0.07, W * 0.09, W * 0.07, W * 0.07, W * 0.09, W * 0.07, W * 0.13, W * 0.12])]
story += [P(per_model_par(m)) for m in MODELS]
story += [table(t_diff, "<b>Table 2.</b> Paired differences relative to English with 95% bootstrap intervals in brackets.", [W * 0.2, W * 0.2, W * 0.2, W * 0.2, W * 0.2]),
          fig("figures/fig2_reliability.png", "<b>Figure 2.</b> Reliability diagrams (marker size proportional to the number of questions in a confidence bin). Points below the dotted diagonal indicate overconfidence.", 0.95),
          fig("figures/fig3_riskcov.png", "<b>Figure 3.</b> Risk-coverage curves: error rate when the model answers only its most confident questions. Lower curves are better.", 0.95),
          P("4.2 Hypothesis verdicts", "h2"),
          table(t_h, "<b>Table 3.</b> Verdicts under the pre-specified decision rules (Malayalam vs English).", [W * 0.06, W * 0.46] + [W * 0.48 / M] * M, wrap_cols=(1,)),
          P(". ".join(hsent(h) for h in ["H1", "H2", "H3", "H4"]) + "."),
          P("4.3 Conformal transfer across languages (RQ4)", "h2")]
story += [P(cf_par(m)) for m in MODELS]
story += [table(t_cf, "<b>Table 4.</b> Mean coverage (average set size out of 4 in parentheses) over 200 random splits. Target coverage 0.90.", [W * 0.2, W * 0.15, W * 0.16, W * 0.17, W * 0.16, W * 0.16]),
          fig("figures/fig4_conformal.png", "<b>Figure 4.</b> Coverage of LAC sets when the threshold is calibrated in-language (blue) or on English only (red). Dotted line: 0.90 target.", 0.95),
          table(t_ts, "<b>Table 5.</b> ECE on held-out test halves after temperature scaling fitted in-language versus on English (lower is better).", [W * 0.22, W * 0.18, W * 0.18, W * 0.22, W * 0.2])]

more_over = n_sup["H2"] > 0
story += [P("5. Discussion", "h1"),
          P(f"<b>Summary of evidence.</b> {'. '.join(hsent(h) for h in ['H1', 'H2', 'H3', 'H4'])}. "
            + ("At least one model showed a larger overconfidence gap in Malayalam than in English, meaning that a confidence threshold chosen on English would be too permissive there. " if more_over else
               "No model showed a significantly larger overconfidence gap in Malayalam, so we do not find evidence that models are disproportionately overconfident there on this benchmark. ")
            + ("English-calibrated conformal sets under-covered Malayalam for at least one model, so conformal guarantees should not be transferred across languages without recalibration. " if n_sup["H4"] > 0 else
               f"English-calibrated conformal sets stayed within {TOL:.2f} of the target on Malayalam for every model in this study. ")),
          P("<b>Practical implication.</b> Where in-language calibration data exist, thresholds and temperature should be fitted per language (Tables 4-5). "
            "Note also that when accuracy is low, valid in-language conformal sets necessarily become large, so coverage can be achieved with sets that carry little information; coverage should be read together with set size."),
          P("<b>Possible explanations (not tested here).</b> Differences between languages may stem from less pretraining data, tokenisation fragmentation of Malayalam and Hindi text into many more tokens [5, 6] "
            "(Table 1 reports prompt length where available), or translation artefacts in the benchmark. This study measures the effects but does not isolate their causes.")]

story += [P("6. Limitations", "h1"),
          P("(1) Reading-comprehension multiple choice is one task; results may differ for open-ended generation. (2) Three languages and a small number of small open models; findings should not be generalised to all models or languages. "
            "(3) Belebele translations are human-verified but may contain artefacts, and options are always scored by letter, which may disadvantage some models. "
            "(4) The instruction is in English for every language; prompting in the target language might change results. "
            f"(5) {N} questions per language gives wide intervals for small effects; conformal averages over splits describe split variability only, not dataset variability. "
            "(6) Possible benchmark contamination in pretraining data is not assessed. (7) Verbalised or sampling-based confidence was not studied except where noted for the Ollama sampling backend.")]

story += [P("7. Conclusion", "h1"),
          P("We provide a controlled, pre-specified comparison of whether language models know when they do not know in English, Hindi and Malayalam, and whether conformal guarantees transfer across languages. "
            "The released pipeline reproduces every table and figure from raw per-question probabilities. Natural extensions are more models and larger samples, further Indic languages, open-ended generation with abstention, and calibration methods tailored to low-resource languages.")]

story += [P("Reproducibility", "h1"),
          P("Code: <font name='Serif-I'>run_eval.py</font> (collects probabilities), <font name='Serif-I'>analyze.py</font> (metrics, bootstrap, conformal, figures), <font name='Serif-I'>build_paper.py</font> (this document). "
            "Raw per-question probabilities are stored in <font name='Serif-I'>results/preds.jsonl</font>; all values in the text and tables are generated from <font name='Serif-I'>results/summary.json</font>.")]

refs = ["C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. On calibration of modern neural networks. <i>ICML</i>, 2017.",
        "D. Hendrycks, K. Gimpel. A baseline for detecting misclassified and out-of-distribution examples in neural networks. <i>ICLR</i>, 2017.",
        "S. Kadavath et al. Language models (mostly) know what they know. <i>arXiv:2207.05221</i>, 2022.",
        "M. Xiong et al. Can LLMs express their uncertainty? An empirical evaluation of confidence elicitation in LLMs. <i>ICLR</i>, 2024.",
        "O. Ahia et al. Do all languages cost the same? Tokenization in the era of commercial language models. <i>EMNLP</i>, 2023.",
        "A. Petrov, E. La Malfa, P. H. S. Torr, A. Bibi. Language model tokenizers introduce unfairness between languages. <i>NeurIPS</i>, 2023.",
        "V. Vovk, A. Gammerman, G. Shafer. <i>Algorithmic Learning in a Random World.</i> Springer, 2005.",
        "A. N. Angelopoulos, S. Bates. A gentle introduction to conformal prediction and distribution-free uncertainty quantification. <i>arXiv:2107.07511</i>, 2021.",
        "B. Kumar et al. Conformal prediction with large language models for multi-choice question answering. <i>arXiv:2305.18404</i>, 2023.",
        "Z. Jiang, J. Araki, H. Ding, G. Neubig. How can we know when language models know? On the calibration of language models for question answering. <i>TACL</i>, 2021.",
        "L. Bandarkar et al. The Belebele benchmark: a parallel reading comprehension dataset in 122 language variants. <i>ACL</i>, 2024.",
        "M. Sadinle, J. Lei, L. Wasserman. Least ambiguous set-valued classifiers with bounded error levels. <i>Journal of the American Statistical Association</i>, 2019.",
        "Y. Romano, M. Sesia, E. J. Candes. Classification with valid and adaptive coverage. <i>NeurIPS</i>, 2020."]
story += [P("References", "h1")] + [P(f"[{i + 1}] {r}", "ref") for i, r in enumerate(refs)]


def decorate(c, doc):
    c.saveState(); c.setFont("Serif", 8); c.setFillColor(colors.grey); c.drawCentredString(A4[0] / 2, 0.5 * inch, str(doc.page))
    if MOCK:
        c.setFillColor(colors.Color(0.8, 0.1, 0.1, alpha=0.13)); c.setFont("Serif-B", 62)
        c.translate(A4[0] / 2, A4[1] / 2); c.rotate(45); c.drawCentredString(0, 0, "SYNTHETIC DATA")
    c.restoreState()


out = "paper/llm_calibration_indic_paper" + ("_DEMO_synthetic" if MOCK else "") + ".pdf"
doc = BaseDocTemplate(out, pagesize=A4, leftMargin=0.85 * inch, rightMargin=0.85 * inch, topMargin=0.8 * inch, bottomMargin=0.85 * inch,
                      title="Do LLMs Know When They Don't Know?", author="Nasrin Sajeer")
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")], onPage=decorate)])
doc.build(story)
print("built", out, doc.page, "pages")

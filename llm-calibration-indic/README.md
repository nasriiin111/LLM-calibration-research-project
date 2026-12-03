# Do LLMs Know When They Don't Know? Calibration and Conformal Abstention in English, Hindi and Malayalam

A controlled study on parallel questions (Belebele): same questions, three languages, language is the only thing that changes.

**Status of this package.** The analysis, statistics, figures and paper generator are tested end-to-end on a *simulated* model
(see `demo/`; that PDF is stamped SYNTHETIC and contains no real results). The real-model backends (`hf`, `ollama`) and the
Belebele loader could not be run in the build environment (no internet/GPU), so they are untested. Run the quick check below first.

## 1. Install
    pip install -r requirements.txt

## 2. Quick check (about 5 minutes) - do this first
    python src/run_eval.py --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --n 30 --out results/check.jsonl
It should print progress and write 90 lines (30 questions x 3 languages). Note the time it took and scale `--n` accordingly.
If the data load fails, download Belebele from its GitHub release, unpack the per-language .jsonl files and pass `--belebele-dir path/`.
Expected fields: link, question_number, flores_passage, question, mc_answer1..4, correct_answer_num (edit `_row` in `src/data.py` if they differ).

## 3. Real run (suggested: 2-3 models, n = 300 to 900)
    python src/run_eval.py --backend hf --model Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct --n 300
Use a free Colab GPU if your laptop is slow (Malayalam prompts are long). Gated models (Llama, Gemma) need a Hugging Face login and licence acceptance.
Ollama alternative: `ollama pull llama3.2:3b`, then `--backend ollama --model llama3.2:3b` (needs logprobs support in your Ollama version;
otherwise `--backend ollama-samples`, a coarse vote-share confidence). Avoid "thinking" models. The run is resumable: re-run the same command to continue.

## 3b. Make sure old simulated results are not mixed in
Do not use `--backend mock` outputs for anything except testing; delete `results/preds.jsonl` if you ever created it with the mock backend.

## 4. Analyse and write the paper
    python src/analyze.py          # results/summary.json + figures/
    python src/build_paper.py      # paper/llm_calibration_indic_paper.pdf

Every number in the paper is computed from your results. Hypotheses H1-H4 and their decision rules are fixed in `src/analyze.py`; the paper reports them whether they come out supported or not.
**Do not edit the hypotheses after seeing results**, and report negative findings as they are.

## 5. Before you submit
- Read the generated paper fully; the "Discussion" text adapts to your verdicts but you should refine it and check every claim against the tables.
- Verify the reference list (written without internet access).
- Understand every metric (ECE, AUROC, AURC, LAC/APS) well enough to explain it.

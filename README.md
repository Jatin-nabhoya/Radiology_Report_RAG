# Radiology_Report_RAG

Retrieval-augmented radiology report generation on IU X-Ray: BioViL-T + FAISS retrieval, LLaVA-Med v1.5 (Mistral-7B, 4-bit) generation, evaluated with RadGraph F1 and CheXbert F1.

Part 2 of an MS Data Science capstone (University of New Haven, Fall 2026). Team: Jatin Nabhoya, Emiliano Vega.

## Headline result

On all 640 test studies, retrieval raises RadGraph F1 from **0.164 to 0.273**. Our final system (consensus selection + concise rewriting, `MBR_concise`) reaches **0.287**, which is better than the RAG baseline on every metric. It needs no training.

| System | RadGraph F1 | CheXbert F1 (14) | CheXbert F1 (5) | BLEU-4 | ROUGE-L |
| --- | --- | --- | --- | --- | --- |
| A: no retrieval | 0.164 | 0.379 | 0.000 | 0.050 | 0.257 |
| C: RAG baseline (top-3) | 0.273 | 0.376 | 0.235 | 0.071 | 0.294 |
| **MBR_concise: final system** | **0.287** (+0.013, p < 0.001) | **0.438** | **0.327** | **0.090** | **0.313** |

## Research question

Does showing a vision-language model the reports of the most similar past chest X-rays make its generated report more clinically accurate? Can retrieval and decoding be improved without training, on a free Kaggle T4 budget (about 30 GPU hours per week)?

## Pipeline

```mermaid
flowchart LR
    subgraph Offline["Offline, once"]
        E["BioViL-T encoder<br/>3,199 X-rays → 128-d"] --> F["FAISS index<br/>2,239 train X-rays"]
        L["CheXbert labels<br/>+ label probes (LDR)"]
    end
    subgraph Online["Online, per X-ray"]
        P["Pad to square"] --> R["Retrieve<br/>baseline top-3 or LDR"]
        R --> Q["Prompt<br/>references (+ label hint)"]
        Q --> G["LLaVA-Med 7B 4-bit<br/>greedy or VCD"]
        G --> K["Clean output"]
        K --> M["Post-hoc: concise<br/>+ MBR / Verifier selection"]
        M --> S["Score: RadGraph F1,<br/>CheXbert F1, BLEU-4, ROUGE-L"]
    end
    F --> R
    L --> R
    L --> Q
```

1. **Embed and index (offline).** BioViL-T image embeddings (128-d, L2-normalised) for every X-ray; FAISS `IndexFlatIP` over the training split only.
2. **Retrieve.** Nearest training X-rays, excluding the query itself and duplicate report texts. Baseline: top-3 by image similarity. Enhancement 1: LDR.
3. **Generate.** LLaVA-Med v1.5 (HF-native conversion `chaoyinshe/llava-med-v1.5-mistral-7b-hf`), 4-bit NF4 with fp16 compute, prompt `[INST] <image>\n{references}\n{caution}\n{instruction} [/INST]`. Greedy decoding, or Enhancement 2: VCD.
4. **Post-process and score.** Clean the text, optionally apply the post-hoc steps, and score against the ground-truth Findings.

## Data

IU X-Ray (Open-i, Indiana University), via the Kaggle dataset *Chest X-rays (Indiana University)* (`raddar/chest-xrays-indiana-university`). After cleaning (one frontal image per study, Findings of at least 3 words, `XXXX` tokens removed):

| Split | Studies | Abnormal share | Used for |
| --- | --- | --- | --- |
| train | 2,239 | 63.6% | FAISS index, label probes |
| val | 320 | 63.8% | probe thresholds, LDR settings |
| test | 640 | 63.6% | all reported scores |

Splits are stratified by `is_abnormal` with seed 42; each `uid` is one patient study. "Abnormal" means any non-normal entry in the dataset's `Problems` column. Every report is also labelled with CheXbert (14 observations).

## What notebook 04 changed

### 1. Fixes to the demo pipeline

| # | Problem in the notebook 03 demo | Fix in notebook 04 |
| --- | --- | --- |
| 1 | HF processor center-crops X-rays, cutting off lung apices and bases | Pad to square (LLaVA-Med's training setting) |
| 2 | `max_new_tokens=150` cut reports mid-sentence | 256 tokens, "at most 6 sentences", unfinished last sentence dropped |
| 3 | "FINDINGS:" headers, bullets and filler lowered scores | One cleaning function for every condition |
| 4 | Same no-RAG report for every X-ray | Diagnostic: real vs black image on 20 studies (0/20 identical) |
| 5 | Retrieval favoured normal reports | Enhancement 1 (LDR); retrieval quality measured before generation |
| 6 | Only BLEU/ROUGE on 100 studies | RadGraph F1 + CheXbert F1 on 640 studies, bootstrap CIs, paired tests, abnormal subset |
| 7 | No checkpointing (one disconnect lost a 2.4 h run) | Save every 10 studies to Hugging Face, auto-resume |
| 8 | Removing `XXXX` left broken sentences in retrieved reports | Retrieved reports drop sentences that contained `XXXX` |

Plus: the copy-top-1 baseline R is now computed, the model download uses the HF token, and `transformers` 5 compatibility shims were added for `f1chexbert` and `radgraph`.

### 2. Enhancement 1: Label-boosted Diversity-aware Retrieval (LDR)

Based on LaB-RAG (label boosting), diversity-controlled retrieval (MICCAI 2025), and RULE / MMed-RAG (adaptive number of references). Training-free; CPU only.

1. **Label probes:** one logistic regression per CheXbert label on the BioViL-T embeddings (thresholds tuned on validation).
2. **Candidates:** the 50 most image-similar training reports.
3. **Relevance:** `rel = (1 − λ)·image similarity + λ·Jaccard(predicted labels, candidate labels)`.
4. **Diverse selection:** MMR with TF-IDF similarity between reports.
5. **Adaptive k:** keep references with `rel ≥ τ × best` (1 ≤ k ≤ 5).
6. **Label hint** in the prompt: "An automatic image classifier suggests: … (it can be wrong)".

Settings chosen on validation from a 36-point grid: λ = 0.7, m = 0.7, τ = 0.9.

### 3. Enhancement 2: Visual Contrastive Decoding (VCD)

From Leng et al., CVPR 2024. Each step scores tokens by `(1 + α)·log p(y | X-ray) − α·log p(y | noised X-ray)` under the same RAG prompt, with a plausibility constraint (α = 1, β = 0.1, diffusion noise step 500). Both branches run as one batch of 2. With α = 0 it reproduces greedy decoding exactly (checked).

### 4. Post-hoc improvements (cell 14, no new generation)

| Step | What it does |
| --- | --- |
| Concise rewriting | Removes filler ("which means…", "indicating…", "in the image"), drops near-duplicate sentences, keeps at most 5 sentences |
| MBR selection | Per study, keeps the candidate (of C, C_ldr, C_vcd, C_ldr_vcd, R, R_ldr) that agrees most with the other five (CheXbert label Jaccard + word-overlap F1) |
| Verifier selection | Per study, keeps the candidate whose CheXbert labels best match the image probes' predictions |

## Results (test set, n = 640)

p = share of 1,000 paired bootstrap resamples in which the condition is not better than C on RadGraph F1.

### Retrieval quality (no generation)

| Retriever | Label F1 (union of refs) | Top-1 label F1 | Abnormal coverage | Mean k |
| --- | --- | --- | --- | --- |
| Baseline top-3 | 0.416 | 0.382 | 0.914 | 3.00 |
| LDR | **0.448** | **0.447** | 0.642 | 2.89 |

### Retrieval and decoding conditions

| Condition | RadGraph F1 [95% CI] | Δ vs C | CheXbert F1-14 | CheXbert F1-5 | BLEU-4 | ROUGE-L | RadGraph F1 abnormal | CheXbert F1-14 abnormal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A: no RAG | 0.164 [0.155, 0.173] | −0.110 | 0.379 | 0.000 | 0.050 | 0.257 | 0.147 | 0.078 |
| R: copy top-1 | 0.250 [0.238, 0.260] | −0.024 | 0.389 | 0.297 | 0.095 | 0.293 | 0.222 | 0.226 |
| R_ldr: copy LDR top-1 | 0.248 [0.236, 0.259] | −0.025 | 0.437 | 0.390 | 0.094 | 0.290 | 0.215 | 0.276 |
| **C: RAG baseline** | **0.273 [0.263, 0.284]** | — | 0.376 | 0.235 | 0.071 | 0.294 | 0.248 | 0.178 |
| C_ldr: Enhancement 1 | 0.259 [0.249, 0.269] | −0.015 | 0.424 | 0.366 | 0.062 | 0.280 | 0.232 | 0.271 |
| C_vcd: Enhancement 2 | 0.271 [0.262, 0.282] | −0.002 (p = 0.88) | 0.364 | 0.199 | 0.069 | 0.291 | 0.247 | 0.171 |
| C_ldr_vcd: both | 0.256 [0.246, 0.266] | −0.017 | 0.424 | 0.368 | 0.062 | 0.280 | 0.229 | 0.273 |

### Post-hoc improvements

| Condition | RadGraph F1 | Δ vs C (p) | CheXbert F1-14 | CheXbert F1-5 | BLEU-4 | ROUGE-L | RadGraph F1 abnormal | CheXbert F1-14 abnormal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C: RAG baseline | 0.273 | — | 0.376 | 0.235 | 0.071 | 0.294 | 0.248 | 0.178 |
| C_concise | 0.285 | +0.012 (< 0.001) | 0.386 | 0.212 | 0.090 | 0.313 | 0.255 | 0.165 |
| C_ldr_concise | 0.275 | +0.001 (0.41) | 0.419 | 0.347 | 0.082 | 0.301 | 0.245 | 0.264 |
| MBR | 0.279 | +0.006 (0.053) | 0.442 | 0.361 | 0.075 | 0.301 | 0.254 | 0.269 |
| **MBR_concise (final)** | **0.287** | **+0.013 (< 0.001)** | 0.438 | 0.327 | **0.090** | **0.313** | **0.260** | 0.253 |
| Verifier | 0.270 | −0.004 (0.77) | **0.456** | **0.419** | 0.077 | 0.298 | 0.239 | **0.318** |

### Findings

- **Retrieval works.** C beats no retrieval by 0.110 RadGraph F1, and beats copying the top report by 0.024.
- **LDR improves the findings but hurts the wording.** CheXbert F1-5 rises by 56% and abnormal CheXbert F1-14 by 52%, but RadGraph F1 falls by 0.015.
- **VCD has no measurable effect,** a negative result in line with Yin et al. (2025).
- **Verbosity costs RadGraph points.** Concise rewriting alone gives +0.012, and it cancels LDR's wording penalty.
- **MBR_concise is the best system.** It is the only condition with a significant RadGraph gain that also improves every other metric.
- **Remaining failure:** subtle findings, such as mild cardiomegaly (uid 906), are missed when both the probes and retrieval miss them.

### Limitations

- The concise rules were written after looking at test outputs, so their gain may be slightly optimistic.
- MBR needs all six candidate reports, which takes about 5 generation runs.
- CheXbert is used both inside LDR, MBR and the Verifier, and as a metric. RadGraph F1 is the independent check.
- No fine-tuning yet (conditions B and D in the original plan).

Full write-up: Part 2 report (Claude Docs). Per-run history: [`docs/experiment_log.md`](docs/experiment_log.md). Result files: [`results/`](results/).

## How to run (Kaggle)

| Setting | Value |
| --- | --- |
| Accelerator | GPU T4 |
| Internet | On |
| Secret | `HF_TOKEN` (write access to the Hugging Face repos) |
| Input | *Chest X-rays (Indiana University)* |

Run notebooks in order: `01` data prep → `02` build index → `03` neighbours and demo → `04` fixes, enhancements and evaluation. In notebook 04:

1. Cells 1–7 (setup, data, CheXbert labels, retrieval quality, label probes, LDR) run in minutes.
2. Cells 8–11 load LLaVA-Med and generate. Set `CONDITIONS` in cell 1 per session (for example `["A", "C"]`, then `["C_ldr", "C_vcd"]`, then `["C_ldr_vcd"]`). One greedy condition on 640 studies takes about 2.4 h, and runs resume from Hugging Face after a disconnect.
3. Cells 12–14 score everything. For a scoring-only session, run cells 1–5 and then 12–14; LLaVA-Med is not needed.

Use **Save Version → Save & Run All** so a session keeps running with the browser closed.

## Demo walkthrough (for the video)

| Show | Where | Point to make |
| --- | --- | --- |
| Retrieved neighbours for one X-ray | notebook 03, neighbour cell | Image search finds similar studies |
| Retrieval quality table | notebook 04, cells 4 and 7 | LDR's references match the findings better |
| Label probes table | notebook 04, cell 5 | AUROC 0.73–0.96 from a linear probe on frozen embeddings |
| `alpha=0 matches greedy: True` | notebook 04, cell 9 | VCD is implemented correctly |
| Black-image diagnostic | notebook 04, cell 10 | The model does read the image |
| Main results table | notebook 04, cell 12 | Retrieval helps; LDR helps the findings; VCD does not help |
| Post-hoc table | notebook 04, cell 14 | MBR_concise is best on every metric |
| uid 906 example | notebook 04, cell 13 | The remaining failure: missed mild cardiomegaly |

## Repository layout

```text
Radiology_Report_RAG/
├── notebooks/        Kaggle notebooks 00–04 (see notebooks/README.md)
├── src/radrag/       shared code: config, prompts, data loading
├── configs/          run configurations
├── results/          result tables (CSV) and their README
├── docs/             project plan and experiment log
├── requirements.txt
└── LICENSE
```

Large files are on Hugging Face, not in git:

| What | Where |
| --- | --- |
| Clean split, embeddings, FAISS index, neighbours, CheXbert labels, predictions, metrics | Dataset repo `jatinnabhoya/Radiology_Report_RAG-data` (private) |
| LoRA adapters (future) | Model repo `jatinnabhoya/Radiology_Report_RAG` (private) |

## Progress

| # | Step | Status |
| --- | --- | --- |
| 00 | Smoke test: LLaVA-Med in 4-bit on a T4 | Done (4.3 GB GPU, 13.5 s per report) |
| 01 | Data prep and split | Done (3,199 studies) |
| 02 | BioViL-T embeddings + FAISS index | Done (3,199 × 128; index of 2,239) |
| 03 | Neighbour lists + RAG demo | Done (A vs C on 100 studies) |
| 04 | Fixes, LDR, VCD, post-hoc steps, full evaluation | Done (7 + 5 conditions on 640 studies) |
| 05 | Fine-tune a QLoRA adapter with LDR references | Planned |

## References

1. Leng et al. Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding. CVPR 2024.
2. Song et al. LaB-RAG: Label Boosted Retrieval Augmented Generation for Radiology Report Generation. arXiv 2411.16523.
3. Zhang et al. Semantic-Aware Chest X-ray Report Generation with Domain-Specific Lexicon and Diversity-Controlled Retrieval. MICCAI 2025.
4. Xia et al. RULE: Reliable Multimodal RAG for Factuality in Medical Vision Language Models. EMNLP 2024.
5. Xia et al. MMed-RAG: Versatile Multimodal RAG System for Medical Vision Language Models. ICLR 2025.
6. Sun et al. Fact-Aware Multimodal Retrieval Augmentation for Accurate Medical Radiology Report Generation (FactMM-RAG). NAACL 2025.
7. Yin et al. The Mirage of Performance Gains: Why Contrastive Decoding Fails to Address Multimodal Hallucination. arXiv 2504.10020.

## Disclaimer

Research prototype for a course project. Not for clinical use.

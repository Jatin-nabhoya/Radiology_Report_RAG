# Results

Small result tables only. Predictions, labels and neighbour lists are on Hugging Face (`jatinnabhoya/Radiology_Report_RAG-data`). All numbers come from notebook 04 on the full test set (640 studies).

| File | What it holds | Source |
| --- | --- | --- |
| `metrics_v2.csv` | 7 retrieval/decoding conditions: RadGraph F1 (+ 95% bootstrap CI), CheXbert micro-F1 (14 and 5 labels), BLEU-4, ROUGE-L, abnormal subset, paired bootstrap vs C | notebook 04, cell 12 |
| `metrics_posthoc.csv` | Post-hoc steps on saved predictions: concise rewriting, MBR selection, Verifier selection | notebook 04, cell 14 |
| `retrieval_quality_test.csv` | Retrieval quality before generation: baseline top-3 vs LDR | notebook 04, cell 7 |
| `label_probes_val.csv` | LDR label probes: validation AUROC, F1 and threshold per CheXbert label | notebook 04, cell 5 |

## Main results (test set, n = 640)

| Condition | RadGraph F1 | CheXbert F1-14 | CheXbert F1-5 | BLEU-4 | ROUGE-L | RadGraph F1 abnormal | CheXbert F1-14 abnormal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A: no RAG | 0.164 | 0.379 | 0.000 | 0.050 | 0.257 | 0.147 | 0.078 |
| R: copy top-1 | 0.250 | 0.389 | 0.297 | 0.095 | 0.293 | 0.222 | 0.226 |
| R_ldr: copy LDR top-1 | 0.248 | 0.437 | 0.390 | 0.094 | 0.290 | 0.215 | 0.276 |
| C: RAG baseline | 0.273 | 0.376 | 0.235 | 0.071 | 0.294 | 0.248 | 0.178 |
| C_ldr: LDR | 0.259 | 0.424 | 0.366 | 0.062 | 0.280 | 0.232 | 0.271 |
| C_vcd: VCD | 0.271 | 0.364 | 0.199 | 0.069 | 0.291 | 0.247 | 0.171 |
| C_ldr_vcd: both | 0.256 | 0.424 | 0.368 | 0.062 | 0.280 | 0.229 | 0.273 |
| C_concise | 0.285 | 0.386 | 0.212 | 0.090 | 0.313 | 0.255 | 0.165 |
| C_ldr_concise | 0.275 | 0.419 | 0.347 | 0.082 | 0.301 | 0.245 | 0.264 |
| MBR | 0.279 | 0.442 | 0.361 | 0.075 | 0.301 | 0.254 | 0.269 |
| **MBR_concise (final)** | **0.287** | 0.438 | 0.327 | **0.090** | **0.313** | **0.260** | 0.253 |
| Verifier | 0.270 | **0.456** | **0.419** | 0.077 | 0.298 | 0.239 | **0.318** |

Not yet run: fine-tuned conditions (B, D).

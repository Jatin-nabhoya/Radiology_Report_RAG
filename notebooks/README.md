# Notebooks

One Kaggle notebook per step. Each one reads its inputs from Hugging Face and writes its outputs back there, so a Kaggle restart never loses work.

| # | Notebook | GPU | Input | Output (on Hugging Face) | Status |
| --- | --- | --- | --- | --- | --- |
| 00 | `00_smoke_test.ipynb` | T4 | 1 X-ray | none | Done |
| 01 | `01_data_prep.ipynb` | None | IU X-Ray CSVs | `iu_xray_clean.csv` | Done |
| 02 | `02-build-index.ipynb` | T4 | Clean split, images | `retrieval/embeddings_all.npy`, `retrieval/faiss_train.index`, `retrieval/index_ids.csv` | Done |
| 03 | `03-rag-pipeline.ipynb` | T4 | Embeddings, index, split | `retrieval/neighbours.json`, `predictions/preds_A_C_n100.csv` | Done |
| 04 | `04-fixes-and-enhancements.ipynb` | T4 | Split, embeddings, index, neighbours | `labels/chexbert_labels.csv`, `retrieval/neighbours_ldr.json`, `predictions/v2/preds_<condition>.csv`, `metrics/metrics_v2.csv`, `metrics/metrics_posthoc.csv` | Done |
| 05 | `05_finetune_ldr.ipynb` | T4 | Train split, LDR neighbours | QLoRA adapter | Planned |

### Notebook 04 at a glance

| Cell | What it does | GPU |
| --- | --- | --- |
| 1 | Setup, HF access, `transformers` 5 shims, `N_TEST` and `CONDITIONS` | No |
| 2 | Data, embeddings, FAISS index; clean retrieved context | No |
| 3 | CheXbert labels for every report | Yes (short) |
| 4 | Retrieval quality of the baseline | No |
| 5–7 | Enhancement 1: label probes, LDR tuning on validation, LDR neighbours | No |
| 8 | LLaVA-Med 4-bit + fixed generation (pad to square, length, cleaning) | Yes |
| 9 | Enhancement 2: VCD + alpha = 0 check | Yes |
| 10 | Diagnostic: real vs black image | Yes |
| 11 | Generate all conditions (resumable) | Yes, about 2.4 h per greedy condition |
| 12 | Evaluation: RadGraph F1, CheXbert F1, BLEU-4, ROUGE-L, bootstrap | Yes (scorers) |
| 13 | Qualitative examples | No |
| 14 | Post-hoc: concise rewriting, MBR and Verifier selection | Yes (scorers) |

## Kaggle setup for every notebook

- **Input:** dataset *Chest X-rays (Indiana University)*, mounted at `/kaggle/input/datasets/raddar/chest-xrays-indiana-university`
- **Secrets:** `HF_TOKEN` (write role); `GITHUB_TOKEN_RADIOLOGY` only if the notebook pushes to GitHub
- **Internet:** on
- **GitHub link:** File → Link to GitHub → `Jatin-nabhoya/Radiology_Report_RAG`, path `notebooks/<NN>_<name>.ipynb`

## Predictions file format (all conditions)

```text
uid, image_path, condition, generated_findings, reference_findings, is_abnormal
```

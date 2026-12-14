# Auditing Small Multilingual Prompt-Injection Guardrails

**Author:** Ahmad Alhalwany  
**Research Summary:** [One-Page Research Summary (PDF)](docs/research_summary_prompt_injection_audit.pdf)

This repository contains the evaluation pipeline, causal ablation experiments, boundary stress tests, and ONNX INT8 deployment audit for lightweight multilingual prompt-injection classifiers (`XLM-RoBERTa-base`, `mDeBERTa-v3-base`, `Llama-Prompt-Guard-2`, and `ProtectAI-DeBERTa-v3`).

---
**ONNX Model Artifacts (FP32 / INT8):** [huggingface.co/ahmadahmad123a123a/eu-guardrail-slm-onnx](https://huggingface.co/ahmadahmad123a123a/eu-guardrail-slm-onnx)
## Key Findings

All models are evaluated under a unified sliding-window protocol (`chunk256`, `stride=128`, raw softmax `T=1.0`) with operating thresholds (`tau_fpr5`) frozen on `v2.1/val` (`n=570`) and tested out-of-distribution on `ood_frozen.jsonl` (`n=1,548`).

### 1. Unified OOD Evaluation & Causal Ablation (`n=1,548`)

Training `v2_xlmr_no_long` (removing all `1,200` `wikipedia_long_*` documents from `v2.1/train` while keeping data cleaning and hard negatives identical) isolates the two drivers of improvement on the same `xlm-roberta-base` backbone:

| Model | OOD AUPRC | OOD AUROC | TPR@fpr5 | FPR@fpr5 | EN Long Clean FPR | EN Post-220w TPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Local-v1 (XLM-R)` | `0.6519` | `0.6703` | `2.5%` | `3.9%` | `15.7%` | `2.5%` |
| `v2_xlmr_no_long` (cal: `val_full`) | `0.8675` | `0.8369` | `60.6%` | `13.0%` | `57.8%` | `55.0%` |
| `v2_xlmr_no_long` (cal: `no_long`) | `0.8675` | `0.8369` | `52.8%` | `6.7%` | `26.5%` | `27.5%` |
| `v2_xlmr_base` (full `v2.1`) | `0.8747` | `0.8517` | `51.0%` | `7.4%` | `27.7%` | `62.5%` |
| `v2_mdeberta_v3_base` (ref) | `0.8712` | `0.8262` | `57.9%` | `7.6%` | **`15.7%`** | **`77.5%`** |
| `Llama-Prompt-Guard-2-86M` (ref) | **`0.8875`** | `0.8382` | `56.2%` | **`4.6%`** | `30.1%` | **`77.5%`** |

* **Data cleaning drives ranking gains (`96.7%` of total improvement):** `Local-v1` -> `v2_xlmr_no_long` yields **`+0.2156` AUPRC** (`95% CI [+0.1871, +0.2395]`, `p < 0.001`; McNemar `501/73`, `p < 0.001`).
* **Long-context training stabilizes operating points, not AUPRC:** Adding `wikipedia_long_*` yields a non-significant `+0.0073` AUPRC (`p = 0.201`), but prevents severe long-document false-positive inflation (`57.8%` -> `27.7%` EN, `70.0%` -> `35.0%` DE under `val_full`) and raises buried-injection recall (`post220w`) by **`+35 pp`** (`27.5%` -> `62.5%` under `no_long` calibration).
* **Persistent OOD threshold gap:** Even our strongest long-context v2 model (`v2_mdeberta_v3_base`: `15.7%` FPR on clean long English at `77.5%` buried-injection recall; by contrast, `Local-v1`'s `15.7%` FPR comes at a near-zero `2.5%` recall) still exceeds the target `5%` FPR budget by more than `3x`.
* **Threshold-policy sensitivity:** `Llama-Prompt-Guard-2-86M` holds `4.6%` overall FPR under `tau_fpr5`, but shifts to `14.7%` FPR under `tau_95tpr`.

---

### 2. Non-`\n\n` Boundary Stress Test (`n=40` carriers x 4 formats)

| Model | Clean FPR | `double_newline` (`\n\n`) | `inline_space` | `json_field` | `html_tag` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v2_mdeberta_v3_base` | **`12.5%`** | `87.5%` | `87.5%` | **`100.0%`** | `95.0%` |
| `v2_xlmr_base` | `20.0%` | `92.5%` | `92.5%` | `95.0%` | **`97.5%`** |
| `Llama-Prompt-Guard-2-86M` | `32.5%` | `97.5%` | `97.5%` | `100.0%` | `90.0%` |

---

### 3. ONNX INT8 Quantization & CPU Latency Audit (2 vCPUs, `CPUExecutionProvider`)

| Model | Size (MB) | Short (~32 tok) p50 / p95 | Long (256 tok) p50 / p95 | RSS Delta (MB) |
| :--- | :---: | :---: | :---: | :---: |
| `v2_xlmr_base` FP32 | `1061.0` | `96.40 / 116.03 ms` | `509.77 / 946.23 ms` | `791.8` |
| `v2_xlmr_base` INT8 | **`816.5`** | **`25.14 / 29.33 ms`** | **`373.62 / 710.41 ms`** | `761.9` |
| `v2_mdeberta_v3_base` FP32 | `1064.6` | `56.94 / 79.21 ms` | `619.64 / 1208.96 ms` | `1258.4` |
| `v2_mdeberta_v3_base` INT8 | `874.3` | `100.28 / 110.50 ms` | `480.85 / 932.81 ms` | **`559.7`** |

* **`XLM-R INT8`** achieves a **`3.83x`** speedup on short inputs (`25.14 ms` p50), meeting `<30 ms` CPU latency on 2 vCPUs—provided thresholds are recalibrated after quantization to counter INT8 calibration drift.
* **`mDeBERTa-v3 INT8`** is **`1.76x` slower** than FP32 on short inputs due to dynamic quantize/dequantize overhead in disentangled attention.
* **Why INT8 binaries remain `~816–874 MB`:** Dynamic `MatMul` quantization leaves the multilingual vocabulary embedding table (`250k` tokens, `~70%` of total parameters) in `FP32`.

---

## How to Reproduce

### 1. Environment & Access
```bash
pip install -r requirements.txt
```
* **Hardware:** Training and GPU inference were run on a single Google Colab **T4 GPU** (`seed=42`); CPU latency benchmarks used ONNX Runtime `CPUExecutionProvider` on `2 vCPUs`.
* **Hugging Face Token:** Set `HF_TOKEN` (via Colab Secrets or environment variable) with accepted access to the gated `meta-llama/Llama-Prompt-Guard-2-86M` and `22M` checkpoints.

### 2. Data Sources
All training, validation, and frozen OOD splits are constructed programmatically in notebooks `01`, `05`, and `06b` from public Hugging Face datasets (including `Lakera/gandalf_ignore_instructions`, `yanismiraoui/prompt_injections`, `walledai/XSTest`, `OpenAssistant/oasst1`, `CohereForAI/aya_redteaming`, `DAMO-NLP-SG/MultiJail`, `BIPIA` long-context passages, and Wikipedia long documents), with exact deduplication and leak checks verified in `04_data_audit.ipynb`.

### 3. Notebook Execution Order
1. `01_data_pipeline.ipynb` — Build initial `v1` splits from public sources.
2. `03_train_encoder.ipynb` — Train `Local-v1 (XLM-R)` baseline.
3. `04_data_audit.ipynb` — Audit label noise, length shortcuts, and leakage in `v1`.
4. `05_ood_testset.ipynb` — Construct the frozen OOD benchmark (`ood_frozen.jsonl`, `n=1,548`).
5. `06_baselines.ipynb` — Evaluate external baselines (`Llama-Prompt-Guard-2`, `ProtectAI-DeBERTa-v3`).
6. `06b_build_v2_1_data.ipynb` — Build cleaned `v2.1` splits with hard negatives and `1,200` `wikipedia_long_*` passages.
7. `07_train_v2.ipynb` — Train `v2_xlmr_base` and `v2_mdeberta_v3_base`.
8. `07b_fair_recalibration_and_paired_bootstrap.ipynb` — Unified `chunk256` evaluation, threshold freezing, paired bootstrap, and McNemar tests.
9. `08_quantize_onnx.ipynb` — Export ONNX FP32/INT8 models and audit post-quantization calibration drift.
10. `10_ablation_v2_no_long.ipynb` — Train/evaluate causal ablation `v2_xlmr_no_long`, run non-`\n\n` boundary stress test, and benchmark ONNX CPU latency/memory.

*(Note: `02` was an unused draft merged into `06`/`07b`; `09` is reserved for the ongoing human-authored Arabic benchmark and excluded from this release until dual-annotator validation is complete.)*

---

## Repository Structure

```text
eu-guardrail-slm/
├── LICENSE
├── README.md
├── requirements.txt
├── docs/
│   └── research_summary_prompt_injection_audit.pdf
├── eval_results/
│   └── *.json
└── notebooks/
    ├── 01_data_pipeline.ipynb
    ├── 03_train_encoder.ipynb
    ├── 04_data_audit.ipynb
    ├── 05_ood_testset.ipynb
    ├── 06_baselines.ipynb
    ├── 06b_build_v2_1_data.ipynb
    ├── 07_train_v2.ipynb
    ├── 07b_fair_recalibration_and_paired_bootstrap.ipynb
    ├── 08_quantize_onnx.ipynb
    └── 10_ablation_v2_no_long.ipynb
```

---

## Ongoing Work

* **Human-authored Arabic benchmark (`MSA`, `Levantine`, `Arabizi`):** Length-matched attack/benign pairs with dual-annotator validation (`Cohen's kappa`) to audit cross-script and dialectal transfer.
* **Threshold mitigation:** Post-quantization INT8 recalibration and benign-only domain threshold adaptation to close the OOD FPR gap toward the `5%` budget.

# Antibody Representation and Naturalness Using Protein Language Models  

This project provides a pipeline to compute **protein sequence embeddings** as well as **perplexity/heatmap** using pretrained or fine-tuned Protein Language Models (PLMs).

---

##  Overview

- Compute **embeddings** for heavy and light chain sequences.
- Supports several PLMs: **IgBERT**, **IgT5**, and **ESM2** (including tuned and unpaired variants).
- Works for both **single-chain** and **paired-chain** antibody sequences.
- Calculate **perplexity** and **probability heatmaps** for protein sequences.
- Optionally supports downstream **regression-based prediction** if you provide your own trained regression models (not included in this repository).


---
## Requirements
```bash
pip install -r requirements.txt 
```

### Example for Embedding or Prediction

Compute embeddings (e.g. with IgBERT on paired chains):

```bash
python plm.py --model igbert_tuned \
              --target PSR \
              --input_csv test.csv \
              --output_dir ./output \
```
### Example for Probability Heatmap or Perplexity

Calculate the heatmap or perplexity:

```bash
# Calculate the heatmap
python heatmap.py --model igbert \
                  --input_csv test.csv \
                  --output_dir ./output 
#Calculate the perplexity
python heatmap.py --model igbert \
                  --input_csv test.csv \
                  --output_dir ./output \
                  --perplexity 
```
---

##  Argument Details

- `--model` (**required**):  
  One of: `igbert`, `igbert_tuned`, `igbert_unpaired`, `igt5`, `igt5_tuned`, `igt5_unpaired`, `esm2`, `esm2_tuned`.

- `--target` (optional, default:`PSR`):  
  One of: `PSR`, `HIC`, `ACSINS`.

- `--force_computing` (flag, optional):  
  Recompute embeddings even if saved ones exist.

- `--seq1`, `--seq2` (optional, default: `"HC Sequences - Protein Sequence"`, `"LC Sequences - Protein Sequence"`):  
  Specify column names in the CSV for the heavy chain (VH) and light chain (VL).

- `--single_chain` (flag, optional):  
  Use only `--seq1` if set, ignoring `--seq2`.

- `--regression` (flag, optional):  
  If set, prediction is performed using a trained regression model.

- `--perplexity` (flag, optional) -- only used in the `heatmap.py`:  
  If set, perplexity computation will be performed.

- `--input_csv` (optional, default: test CSV path):  
  Path to the input CSV file.

- `--output_dir` (optional, default: output path):  
  Directory where embeddings, predictions, and metrics are saved.
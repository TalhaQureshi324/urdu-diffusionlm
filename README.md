# urdu-diffusionlm

Urdu DiffusionLM: a small discrete masked diffusion language model built from
scratch on Urdu literature (Generative AI & LLM, Fall 2026, Assignment 4).

This project continues Assignment 3 (Urdu MiniGPT). The Assignment 3
tokenizer, corpus, preprocessing pipeline and Transformer components are
reused; the diffusion model itself is trained from randomly initialized
weights. The trained MiniGPT checkpoint is kept as the autoregressive
baseline.

**Pipeline:** Urdu text → token IDs → random masking → bidirectional
Transformer → vocabulary logits → iterative reconstruction.

## Repository layout

| Path | Purpose |
| --- | --- |
| `Urdu_MiniGPT_Dataset/` | Course-provided poetry/prose corpus, train/val/test splits (unchanged) |
| `corpus.py` | Corpus reading + Unicode normalization (Assignment 3) |
| `tokenizer.py` | SentencePiece BPE tokenizer (Assignment 3) + dedicated `[MASK]` token at ID 2000 (Assignment 4, req. 1.1) |
| `prepare_data.py` | Encode all splits to token ID arrays |
| `attention.py` | Multi-head self-attention: causal (A3 baseline) + bidirectional with padding masks (Assignment 4, req. 3.1) |
| `gpt_model.py`, `gpt_train.py` | Assignment 3 MiniGPT baseline (kept for comparison) |
| `sequences.py` | Fixed-length windows with unshifted targets + corruption eligibility (Assignment 4, req. 1.2) |
| `corruption.py` | Forward diffusion: independent random masking, per-sequence timesteps (Assignment 4, req. 2.1) |
| `schedules.py` | Linear and cosine masking schedules m(t) (Assignment 4, req. 2.2) |
| `diffusion_model.py` | Diffusion Transformer: config + learned timestep embedding (req. 3.2), full assembly (req. 3.3–3.4) |
| `scripts/` | Demonstration and verification scripts |
| `experiments/` | Controlled experiments (7.1–7.5) and comparative metrics |
| `challenges/` | Urdu generation challenges (unconditional, infilling, backward, constrained, poetry) |
| `results/` | Plots, generation traces, metrics |
| `runs/` | Training runs: `best.pt` (Git-ignored, shared via Google Drive), metrics, configs |
| `artifacts/` | Fitted tokenizer and encoded token statistics |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce the data pipeline

```bash
python prepare_data.py
```

## Train the baseline (Assignment 3 MiniGPT)

```bash
python prepare_data.py
python gpt_train.py --train-ids artifacts/data/train.npy \
  --val-ids artifacts/data/val.npy \
  --tokenizer artifacts/tokenizer/tokenizer.model \
  --context-length 128 --d-model 128 --heads 4 --layers 4 \
  --dropout 0.1 --seed 42 --max-steps 1000 --out-dir runs/gpt_baseline
```

## Train the diffusion model

Added in upcoming commits; commands will be documented here.

## Checkpoints

Large checkpoints are shared through Google Drive (links added at submission):
- DiffusionLM best checkpoint: _pending_
- Assignment 3 MiniGPT baseline checkpoint: _pending_

## Group

| Member | Primary responsibility |
| --- | --- |
| 1 | Tokenizer adaptation, forward corruption and masking schedules |
| 2 | Bidirectional attention and diffusion architecture |
| 3 | Training objective, training pipeline and reverse diffusion |
| 4 | Generation challenges, experiments and integration |

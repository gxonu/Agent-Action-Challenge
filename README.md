<div align="center">
<h1>AI Agent Action Prediction</h1>
<h4>Predicting a Coding Agent's Next Action from the Request and Session History</h4>

<a href="https://gxonu.github.io/">Geonwoo Kim</a> and team oh-my-sinsa (Inha University)
<br/>
<sub>2026 AI·SW University Digital Competition, AI Track</sub>

[![Challenge](https://img.shields.io/badge/DACON-Challenge-1f6feb.svg)](https://dacon.io/competitions/official/236694/overview/description)
[![Leaderboard](https://img.shields.io/badge/DACON-Leaderboard-76b900.svg)](https://dacon.io/competitions/official/236694/leaderboard)
[![한국어](https://img.shields.io/badge/README-한국어-6b7280.svg)](README.ko.md)

</div>

<p align="center"><img src="assets/pipeline-overview-en.png" width="100%" alt="Prediction pipeline"></p>

## About

Given the **current user request**, the **conversation and action history**, and the **workspace state**, our model predicts which of **14 actions** a coding agent takes next (read a file, search, edit, run tests, and so on). It combines three encoders, mmBERT, bge-m3, and mDeBERTa-v3, in a conditional ensemble that spends extra compute only on uncertain samples. The final submission scored **0.78837 Macro-F1**.

| Item | Value |
|---|---|
| Data | 70,000 training samples, 30,000 hidden test samples |
| Metric | Macro-F1 over 14 classes |
| Limits | 1 GB package, 10 minutes of inference on a T4, offline |

## 🚀 Code Release

- ✅ int8 weight packing: [`src/int8_pack.py`](src/int8_pack.py)
- ✅ Per-class bias tuning: [`src/bias_tune.py`](src/bias_tune.py)
- ✅ Method, experiment log, and validation notes (in Korean): [`docs/`](docs)

The full training code, competition data, trained weights, and final submission package are not included, so this repository alone does not reproduce the score.

## 📊 Results

| Method | Public Macro-F1 ↑ |
|---|---:|
| mmBERT, single model | 0.77585 |
| mmBERT + bge-m3, int8 package | 0.78213 |
| + mDeBERTa-v3 | 0.78385 |
| + longer history (8 → 12 items) and conditional inference | 0.78700 |
| **+ longer input (768 / 512 tokens), final** | **0.78837** |

Several settings changed between submissions, so a gap should not be credited to one technique alone. For reference, the official TF-IDF + Logistic Regression baseline is recorded as 0.4312. That value was confirmed by a participant and matches our local cross-validation, but we do not have its original scoring record. See the [score evidence](docs/results-audit.md) (in Korean).

## 💡 Key Idea

| Observation | Design choice |
|---|---|
| The same request leads to different actions depending on what happened before | **Serialize the session**: tag the history, workspace state, and request, and truncate the oldest history first |
| Different encoders make different mistakes | **Combine three architectures**: ModernBERT, XLM-R, and DeBERTa |
| Running every model on every sample exceeds the time limit | **Conditional inference**: run extra models only where the top two scores are close |
| fp16 weights exceed 1 GB | **Pack weights**: per-row int8 storage and vocabulary pruning, restored to fp16 at load time |

## 🏋️ Training

| Model | Max length | History items | Epochs |
|---|---:|---:|---:|
| `jhu-clsp/mmBERT-base` | 768 | 12 | 8 |
| `BAAI/bge-m3` | 512 | 12 | 8 |
| `microsoft/mdeberta-v3-base` | 512 | 8 | 12 |

All models use class-weighted cross-entropy, adversarial training on embeddings (FGM), and layer-wise learning rate decay (LLRD).

## 🔍 What We Learned

- **Split by session.** Steps from one session share history. A random split reported 0.807, while a session-level split gave 0.767.
- **Keep removed data in validation.** Training without one session type raised local validation by 0.0083, but the public score fell from 0.78700 to 0.71780. The exact cause was not isolated.
- **Check for label leakage.** An input-editing method gained 0.0199 when labels helped choose which samples to edit, and lost 0.0009 without them.

## 🛠️ Usage

```bash
pip install torch transformers==4.48.3 safetensors scikit-learn numpy
```

```python
# run from src/
from int8_pack import save_int8, load_int8
from bias_tune import tune_bias

save_int8(model, tokenizer, "packed/")          # int8 on disk
model = load_int8("packed/", device="cuda")     # restored to fp16

bias, before, after = tune_bias(val_probs, val_labels)
pred = (test_probs + bias).argmax(axis=1)
```

<details>
<summary><b>Repository structure</b></summary>

```
├── src/       # int8 packing and bias tuning
├── docs/      # Method, experiment log, validation notes, score evidence (Korean)
└── assets/    # Figures
```

</details>

## 🙏 Acknowledgements

Training techniques, input format, model compression, and conditional prediction were informed by [Roka-jsj/Action_Decision](https://github.com/Roka-jsj/Action_Decision). We reproduced it first, then added ModernBERT and longer inputs. Pretrained models: [mmBERT](https://huggingface.co/jhu-clsp/mmBERT-base), [bge-m3](https://huggingface.co/BAAI/bge-m3), and [mDeBERTa-v3](https://huggingface.co/microsoft/mdeberta-v3-base). The pipeline figure was made with an image generation tool.

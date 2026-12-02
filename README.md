<div align="center">

# 🛡️ SAFE-MEME

### Structured Reasoning Framework for Robust Hate Speech Detection in Memes

[![Paper](https://img.shields.io/badge/ACM_TIST-10.1145%2F3831689-0085CA.svg)](https://doi.org/10.1145/3831689)
[![arXiv](https://img.shields.io/badge/arXiv-2412.20541-b31b1b.svg)](https://arxiv.org/abs/2412.20541)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)

**Palash Nandi &nbsp;·&nbsp; Shivam Sharma &nbsp;·&nbsp; Tanmoy Chakraborty**

_Indian Institute of Technology Delhi &nbsp;·&nbsp; Aalto University_

[📄 **Paper (ACM TIST)**](https://doi.org/10.1145/3831689) &nbsp;•&nbsp;
[📝 **arXiv**](https://arxiv.org/abs/2412.20541) &nbsp;•&nbsp;
[💾 **Datasets**](datasets/) &nbsp;•&nbsp;
[⬇️ **Pre-trained models**](https://drive.google.com/drive/folders/1PWESNhZIDa1YL6aipVyrl_Pwo4LYo1Zu?usp=sharing)

</div>

<p align="center">
  <img src="assets/overview.png" width="880"><br>
  <em>SAFE-MEME detects fine-grained hate in memes via (a) Q&amp;A-style reasoning and (b) hierarchical categorization (Figure 1).</em>
</p>

> ⚠️ **Content warning:** This repository studies hateful content and contains examples that some
> readers may find offensive. The material is provided solely for research purposes.

**SAFE-MEME** (**S**tructured re**A**soning **F**ram**E**work) is a multimodal framework for
fine-grained hate speech detection in memes. Memes often encode sensitive ideas through the
interplay of image and text, requiring contextual knowledge to interpret correctly. SAFE-MEME
tackles this with structured, Chain-of-Thought–style reasoning and comes in two variants:

- **SAFE-MEME-QA** — a Q&A-style reasoning approach that sequentially generates relevant
  question–answer pairs to deconstruct a meme before inferring its label.
- **SAFE-MEME-H** — a hierarchical classification approach that first produces a detailed visual
  description and then categorizes the meme as **explicit**, **implicit**, or **benign**.

---

## Contents

- [Highlights](#highlights)
- [Datasets](#datasets)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Citation](#citation)
- [License](#license)

---

## Highlights

- Two novel English meme datasets — **MHS** (standard) and **MHS-Con** (confounding) — for
  benchmarking fine-grained hate speech detection.
- A structured reasoning framework with two complementary variants (**SAFE-MEME-QA** and
  **SAFE-MEME-H**).
- Benchmarking against a broad set of unimodal, multimodal, and task-specific baselines, including
  closed-source models (GPT-4o, Gemini 2.5).
- An ablation study across intra-variant configurations, with qualitative evaluation and detailed
  error analysis.
- SAFE-MEME-H shows that fine-tuning a single-layer adapter over a pre-trained T5-base can rival or
  surpass fully fine-tuned models for fine-grained hateful meme detection.

---

## Datasets

Each meme is labelled as **explicit**, **implicit**, or **benign**, and augmented with a *general
description* and *question–answer* pairs that explain the assigned label.

<p align="center">
  <img src="assets/mhs_example.png" width="820"><br>
  <em>An annotated MHS instance: hatefulness label + general description + Q&A pairs (Figure 2).</em>
</p>

<p align="center">
  <img src="assets/mhscon_example.png" width="820"><br>
  <em>An MHS-Con instance: one visual paired with explicit, implicit, and benign text variants (Figure 3).</em>
</p>

| Dataset   | Explicit | Implicit | Benign | Total | Splits (train / val / test) |
|-----------|:--------:|:--------:|:------:|:-----:|:----------------------------:|
| **MHS**     | 795      | 753      | 685    | 3,343 | 2,233 / 305 / 805            |
| **MHS-Con** | 409      | 420      | 409    | 1,238 | —                            |

- **MHS** captures fine-grained hateful abstractions in regular scenarios, spanning nine protected
  categories.
- **MHS-Con** is a stress test for confounding cases: each instance has three paraphrased variants
  (explicit, implicit, benign) conditioned on the same visual but different textual content.

<p align="center">
  <img src="assets/protected_groups.png" width="760"><br>
  <em>Distribution of protected groups in MHS across explicit, implicit, benign, and all categories (Figure 4).</em>
</p>

The datasets live under [`datasets/`](datasets/):

```
datasets/
├── MHS/
│   ├── MHS_train.xlsx
│   ├── MHS_validation.xlsx
│   ├── MHS_test.xlsx
│   └── MHS_images/
└── MHS_Con/
    ├── MHS-Con.xlsx
    └── MHS-Con_images/
```

All memes were sourced from publicly accessible web pages and contain no user information.

---

## Repository Structure

```
.
├── datasets/                 # MHS and MHS-Con datasets (xlsx + images)
├── pyFiles/                  # Source code
│   ├── SAFE-MEME_QA/         # SAFE-MEME-QA variant
│   └── SAFE-MEME-H/          # SAFE-MEME-H variant
├── trained_cards/            # Trained linear projectors ("cards")
├── timm/                     # Vision backbone utilities
├── Instruction Guidelines for SAFE-MEME-QA.txt
├── Instruction Guidelines for SAFE-MEME-H.txt
├── Instruction Guidelines for SAFE-MEME-H (MHS-Conf).txt
├── SAFE_MEME_installations.txt
├── LICENSE
└── README.md
```

---

## Installation

SAFE-MEME is built on top of [`amazon-science/mm-cot`](https://github.com/amazon-science/mm-cot)
(T5-base text encoder + ViT vision encoder).

**1. Create and activate the environment**

```bash
conda create -n p0_SAFE_MEME python=3.10 pip
conda activate p0_SAFE_MEME
```

**2. Install dependencies** (see [`SAFE_MEME_installations.txt`](SAFE_MEME_installations.txt) for
the full, pinned list)

```bash
pip install transformers==4.30.0
pip install "huggingface-hub>=0.4.0"
pip install numpy==1.23.2 pandas==1.4.3 nltk==3.6.6
pip install openai==0.23.0 sentence-transformers==2.2.2
pip install rouge==1.0.1 rouge_score==0.1.2 evaluate==0.4.0
pip install "rich>=13.3.2"
```

**3. Set up the `mm-cot` workspace**

1. Clone and install [`amazon-science/mm-cot`](https://github.com/amazon-science/mm-cot) and run
   `pip install -r requirements.txt`.
2. Change into the `mm-cot` directory.
3. Add or replace the following folders in `mm-cot`: `timm`, `vision_features`, and `unit_models`
   (these can also be trained from scratch). Pre-trained artifacts are available
   [here](https://drive.google.com/drive/folders/1PWESNhZIDa1YL6aipVyrl_Pwo4LYo1Zu?usp=sharing).
4. Copy all `.py` files from [`pyFiles/`](pyFiles/) into the `mm-cot` folder.
5. Create two output folders: `results` and `resultsConf`.

---

## Usage

Both variants follow a two-stage sequential pipeline. The commands below are representative; the
complete, step-by-step commands (checkpoints, execution modes, and card paths) are in the
instruction guideline files.

### SAFE-MEME-QA

<p align="center">
  <img src="assets/safememe_qa.png" width="840"><br>
  <em>SAFE-MEME-QA architecture: question generation (Phase 1) and response generation (Phase 2); the label is resolved via regex (Figure 6).</em>
</p>

Stage 1 trains the query-generation module and Stage 2 the response-generation module; evaluation
then generates queries and responses before formatting the final result. For example, to train the
query generator:

```bash
CUDA_VISIBLE_DEVICES=0 python3 main_trainUnitModels.py \
    --full_FT YES --img_type vit --execution_mode trainAllQueryGen \
    --user_msg rationale --epoch 50 --lr 5e-5 --output_len 128 \
    --use_caption --use_generate --prompt_format QCM-E \
    --output_dir experiments --final_eval
```

➡️ Full commands: [`Instruction Guidelines for SAFE-MEME-QA.txt`](Instruction%20Guidelines%20for%20SAFE-MEME-QA.txt)

### SAFE-MEME-H

<p align="center">
  <img src="assets/safememe_h.png" width="840"><br>
  <em>SAFE-MEME-H architecture: contextual description generation with category-specific projectors (Phase 1) and hierarchical classification (Phase 2) (Figure 7).</em>
</p>

Stage 1 generates a rich general description (`Y_gdesc`); Stage 2 performs hierarchical
classification (benign/hate, then implicit/explicit) using the trained linear projector cards.

➡️ Training and inference commands: [`Instruction Guidelines for SAFE-MEME-H.txt`](Instruction%20Guidelines%20for%20SAFE-MEME-H.txt)
➡️ Inference on the MHS-Con dataset: [`Instruction Guidelines for SAFE-MEME-H (MHS-Conf).txt`](Instruction%20Guidelines%20for%20SAFE-MEME-H%20%28MHS-Conf%29.txt)

---

## Results

On **MHS** (macro-F1), the strongest variants are **SAFE-MEME-QA (M7)** and **SAFE-MEME-H (M11)**.
Full benchmarking against unimodal, multimodal, and task-specific baselines — including GPT-4o and
Gemini 2.5 — and the complete ablation study are reported in the paper (Tables 3–5).

<p align="center">
  <img src="assets/results_table.png" width="900"><br>
  <em>Benchmarking on MHS against unimodal (UM-T), multimodal (MM), and task-specific (TSB)
  baselines (Table 3). ★ marks the best open-source baseline and ✠ the best closed-source baseline.</em>
</p>

**Key takeaways:**

- SAFE-MEME-QA (M7) is the strongest variant on both datasets.
- SAFE-MEME-H (M11) is the strongest variant on MHS.
- The single-layer adapter of M11 (over a pre-trained T5-base) attains performance comparable or
  superior to the fully fine-tuned M10 — fully fine-tuning with a Q&A setup remains more effective
  for confounding cases.

---

## Citation

If you use SAFE-MEME, the MHS dataset, or the MHS-Con dataset in your work, please cite:

```bibtex
@article{10.1145/3831689,
  author    = {Nandi, Palash and Sharma, Shivam and Chakraborty, Tanmoy},
  title     = {SAFE-MEME: Structured Reasoning Framework for Robust Hate Speech Detection in Memes},
  year      = {2026},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  issn      = {2157-6904},
  url       = {https://doi.org/10.1145/3831689},
  doi       = {10.1145/3831689},
  note      = {Just Accepted},
  journal   = {ACM Trans. Intell. Syst. Technol.},
  month     = jul,
  keywords  = {Hate Detection, Explanation Generation, Visual Large Language Models}
}
```

---

## License

This project is released under the [MIT License](LICENSE).

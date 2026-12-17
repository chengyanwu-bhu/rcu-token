# RCU-Token: Reaction-Center Unit Tokenization for Retrosynthesis Language Models

Official code and derived results for the manuscript **"Reaction-Center Unit Tokenization for Retrosynthesis Language Models: Vocabulary, Taxonomy, and Decision-Chain Compression"** (Chemical Science submission, 2026; release v1.0.0).

The reaction-center unit (RCU) is a typed token centered on the bond-forming atom of a retrosynthetic disconnection: a functional-group match (27 SMARTS, fixed priority) is preferred when available, otherwise a radius-2 topological signature is used. Each disconnection is serialized as a short sequence of RCU tokens paired with leaving-group descriptors. The repository contains the data-processing, tokenization, training, evaluation and figure-generation code, the six matched G4 tokenization datasets, vocabularies, evaluation outputs and the 500-case human gold standard.

## Key results (test n = 20,011; 3 seeds unless noted)

| Tokenization | Reference length L | Exact match | Token accuracy | Bits / sequence |
|---|---:|---:|---:|---:|
| **RCU** | 2.69 | **0.3993 ± 0.0046** | 0.546 | **5.75 ± 0.07** |
| RCU + deterministic attributes | 7.58 | 0.3858 ± 0.0013 | 0.626 | 6.41 ± 0.02 |
| Atom environments | 15.36 | 0.2826 ± 0.0138 | 0.549 | 9.80 ± 0.43 |
| BRICS fragments | 4.32 | 0.2774 ± 0.0066 | 0.464 | 8.80 ± 0.13 |
| Characters | 24.00 | 0.2768 ± 0.0070 | 0.511 | 10.66 ± 0.18 |
| BPE (learned subword) | 11.91 | 0.2316 ± 0.0038 | 0.454 | 12.80 ± 0.14 |

- Vocabulary (matched denominator, 499,592 tokenized instances): whole-synthon units give 333,984 types (ratio 0.6685; 20,749 types with N >= 3 cover 31.6%) versus 11,363 RCU types (ratio 0.0227; 3,852 types cover 98.2%). Corpus-wide whole-synthon audit including 375,979 whole-molecule fragments: 879,140 instances, 574,507 types (0.654), 33.2% coverage.
- Human gold standard (500 stratified cases, two independent rounds): 458/500 = 91.6% (95% CI 88.8-93.7%); the two rounds gave 92.0% and 91.3% (Fisher p = 0.87, a test for difference, not equivalence); method-level defects <= 1.7%.
- Data efficiency: with 5% of the training data (8,087 reactions) RCU reaches 9.4%, exceeding atom (7.4%) and character (6.4%) baselines trained on 50% of the data and approaching BRICS fragments (10.0%); it remains below the attribute-augmented variant (19.1% at 50%).
- Out-of-distribution and scaling: RCU remains first on a scaffold-disjoint split (0.2858), a temporal split (0.2668) and across 3.36M / 7.9M / 20.5M-parameter models (0.2378 / 0.3299 / 0.4051 at 10 epochs, seed 42).
- Mechanism: decision-chain compression. RCU has the lowest sequence-level residual information (5.75 bits/sequence) with fewer sequential decisions, while per-token accuracy is not better than atom or character tokens (teacher-forced token accuracy 0.753 vs 0.885 / 0.918; bits/token 1.560 vs 0.599 / 0.427). Type-level loss: 333,984 unique synthons collapse onto 11,363 RCU tokens (mean 29.4 synthons/token; median 1; p95 28; max 72,577 for [FG:aryl@C]).

## Repository layout

```
src/                       Python source (data preparation, RCU extraction, tokenization,
                           serialization, splits, G4 dataset builders, training, evaluation, figures)
data/g4c/<variant>/        Matched G4 datasets (train 161,755 / val 20,341 / test 20,011)
data/vocab/                Vocabularies for rcu, attr, atom, frag, char, bpe
data/gold_standard/        500-case gold standard (first 200 + extension 300) with verdicts and notes
data/splits_reactype_compact.parquet  Split assignments, year and T1-T5 labels for 541,791 serialized reactions
data/eval/                 Per-run evaluation outputs (G4 main, efficiency, U1 NLL/bits, OOD, scaling, U6 pilot)
figures/                   Submission figures at 600 dpi (PNG)
SI/                        Supplementary Information text and data workbook (Tables S1-S13)
```

## Reproducing the main table

Requirements: Python 3.12, RDKit 2024.09.6, PyTorch 2.x, pandas 3.x, pyarrow, matplotlib, Pillow, tokenizers 0.23.3 (see `requirements.txt`).

```
pip install -r requirements.txt

# Evaluation only (checkpoints are not redistributed; retrain with the commands below)
python -m synthon_token.src.eval_final --data data/g4c/rcu --ckpt runs/g4/main/rcu/seed42/ckpt/best.pt --split test

# Train the RCU variant (3 seeds; GPU recommended)
python -m synthon_token.src.train --data data/g4c/rcu --out runs/g4/main/rcu/seed42 --epochs 20 --bs 256 --lr 3e-4 --seed 42 --device cuda
```

The data preparation pipeline expects the public USPTO grants dataset (Lowe, 1976-Sep 2016; see Data availability). Paths in `src/config.py` can be pointed to a local mirror.

## Data and code availability

- Code, RCU vocabularies, the six G4 datasets, evaluation outputs, the 500-case annotation table and the compact split/reaction-type table are in this repository (tag `v1.0.0`).
- Supplementary Information (text and Tables S1-S13, including full run manifest) is in `SI/`.
- The full deduplicated 1,090,333-reaction table is available from the corresponding author on reasonable request and will be deposited at Zenodo upon acceptance; split and reaction-type assignments for the 541,791 serialized reactions are included as `data/splits_reactype_compact.parquet`.
- Source reactions derive from the public USPTO grants dataset released by Lowe (1976-Sep 2016). No proprietary or subscription reaction database was used.

## License

Code is released under the MIT License (see `LICENSE`). Derived tables and figures are released under CC BY 4.0, consistent with the public-domain status of the USPTO source data.

## Citation

If you use this repository, please cite the article (citation details to be added upon publication) and this repository release v1.0.0.

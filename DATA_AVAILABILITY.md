# Data availability

Source reactions: public USPTO grants dataset released by Lowe (1976 to September 2016), DOI 10.6084/m9.figshare.5104873.v1. No proprietary or subscription database was used.

Included in this repository (release v1.0.0):

- `src/`: all data-preparation, RCU extraction, tokenization, split, dataset-building, training, evaluation and figure-generation scripts.
- `data/g4c/`: the matched-budget G4 datasets for all six tokenizations (`rcu`, `attr`, `atom`, `frag`, `char`, `bpe`): train 161,755, validation 20,341, test 20,011 rows each.
- `data/vocab/`: center/LG/input/output vocabularies for the six variants.
- `data/gold_standard/`: the 500-case stratified annotation table (first round 200 + independent extension 300), with per-case verdicts and notes.
- `data/splits_reactype_compact.parquet`: 541,791 serialized reactions with random/scaffold/time split assignments, year and T1-T5 reaction type.
- `data/eval/`: per-run evaluation outputs (G4 main results, data-efficiency, U1 NLL/bits, scaffold and time OOD, model-size scaling, U6 pilot).
- `figures/`: submission figures (600 dpi PNG).
- `SI/`: Supplementary Information text and `CS_RCU-Token_SI_data.xlsx` (Tables S1-S13).

Available from the corresponding author and to be deposited at Zenodo upon acceptance:

- full 1,090,333-row deduplicated reaction table with canonical keys (split and reaction-type assignments for the 541,791 serialized subset are already included in this repository).

The 200-case and 300-case annotation questionnaires contain patent reaction records only and no personal data. The 500-case verdict table is included as part of the study record.

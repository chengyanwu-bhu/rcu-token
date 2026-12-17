# Supplementary Information

**Reaction-Center Unit Tokenization for Retrosynthesis Language Models: Vocabulary, Taxonomy, and Decision-Chain Compression**

Cheng-Yan Wu, Yutong Li, Hongtao Zhang, Tianyu Liang, Mingyu Tian, Yang Li, Keli Zhong and Lijun Tang

College of Chemistry, Bohai University, Jinzhou 121013, China

> This file is the text of the Supplementary Information (SI). Machine-readable tables S1–S13 are provided in `CS_RCU-Token_SI_data.xlsx`. References cited here use the numbering of the main article.

---

## SI-1 Data, sanitization and deduplication

Source: public USPTO grants dataset (Lowe), 1,808,937 records (1976–September 2016). CXSMILES extensions (`|...|` blocks appended to reaction strings) were removed before splitting into reactants and products; each component was sanitized with RDKit 2024.09.6. Sanitization failures were 754 records (0.04%). Reactions were then deduplicated by a canonical key built from unmapped, RDKit-canonicalized reactant and product SMILES sorted by string; 1,090,333 unique transformations were retained after removing 717,850 duplicates from the 1,808,183 sanitized records (39.7% duplicate rate). Within-patent duplicates (the same reaction and patent) account for 1.22% of raw records (22,069 records); most repeated entries correspond to the same transformation disclosed in multiple patents (median report count 1; maximum 282; 5,849 transformations reported at least ten times). All frequency counts in the main text use unique transformations.

Atom mapping for labelling used RXNMapper on all unique reactions; 1,088,647 reactions (99.85%) returned a mapping, and 554,842 (51.0%) had confidence ≥ 0.6 and form the high-confidence set (median confidence 0.613). Mapping was used only to construct labels offline; inference uses unmapped product SMILES in all models.

Three splits were generated on unique transformations (the serialized split assignments are available from the corresponding author; the public GitHub release v1.0.0 provides the derived tables that support the main results): random (8:1:1 grouped by canonical key), scaffold-disjoint (Murcko scaffold after removing atom-map numbers; zero scaffold overlap between train and test) and temporal (train ≤ 2010, validation 2011–2013, test ≥ 2014). Split sizes: random train 433,432 / validation 54,179 / test 54,180 (for the 541,791 serialized records); scaffold train 167,794 (G4c_scaf); time 112,748 training reactions for the filtered G4 subset (test 45,758).

## SI-2 Reaction-center unit: rules and worked examples

Rules, in order: (1) remove atom-map numbers; (2) find the attachment point: heavy atom c bonded to a dummy (*); (3) check the 27 functional-group SMARTS in fixed priority order (Table S2); the first match containing c defines `[FG:<class>@<element>]`; (4) otherwise define the radius-2 neighborhood of c plus all ring atoms of c, and token `[SIG:<c-element><degree>-<sorted neighbor labels>]`, where labels are element + heavy-atom degree and dummy is `*`; (5) add all dummy atoms and their neighbors to the subgraph (multi-site preservation); (6) neutralize isolated formal charges on N/O/S that are not paired with an opposite charge; restore implicit hydrogens; (7) for multiple reactive centers in one record, join tokens with the separator token.

Worked examples (verified against the implementation):

| synthon (dummy = *) | RCU token | RCU subgraph |
|---|---|---|
| `*c1ccc(C)cc1` | `[FG:aryl@C]` | `*c1ccccc1` |
| `*C(=O)N(C)C` | `[FG:amide@C]` | `*C(N)=O` |
| `*CC(C)C` | `[SIG:C2-*-C3-C1-C1]` | `*CC(C)C` |
| `*C(=O)c1ccccc1` | `[SIG:C3-*-O1-C3-C2-C2]` | (subgraph sanitization failed; token retained) |

Leaving-group token: for each leaving-group component, count non-carbon heavy atoms by element and bin total heavy-atom count as XS (≤1), S (2–3), M (4–8), L (9–20), XL (>20); format `[LG:<element counts>-<bin>]` (e.g. `[LG:O1-XS]`, `[LG:Br1-XS]`, `[LG:O2-M]`; `[LG:none]` when no atom is lost). Whole-molecule records (no leaving group) are serialized separately with a scaffold token `[SCAF:...]` and are excluded from G4.

## SI-3 Reaction-type taxonomy (T1–T5)

Definitions use three extracted quantities: number of components losing a leaving group (`n_sites`), attachment points in the retained synthon (`attach`) and maximum heavy atoms in the leaving group.

| Type | Definition | Count (n=554,842) | Share |
|---|---:|---:|---:|
| T1 single-site coupling | 1 site, 1 attachment, LG heavy atoms > 2 | 69,420 | 12.51% |
| T2 multi-component coupling | ≥2 components each losing a LG | 49,074 | 8.84% |
| T3 condensation/substitution | 1 site, 1 attachment, LG heavy atoms ≤ 2 | 171,977 | 31.00% |
| T3b double attachment | 1 site, ≥2 attachments | 72,057 | 12.99% |
| T4 no leaving group | no atom lost | 102,474 | 18.47% |
| T4b heteroatom loss | LG is a single O/S/N atom | 87,325 | 15.74% |
| T5 parsing failure | — | 2,515 | 0.45% |

Pre-registered gate: T4 + T4b + T5 = 34.66% (192,314 of 554,842), below the 45% threshold; gate passed.

## SI-4 Human gold standard

Questionnaire: each case displays the product, substrate with reactive atoms highlighted (orange hollow circles), extracted RCU subgraph, leaving group and the resulting token(s). Annotators choose correct / too coarse / wrong and may add a free-text note.

First round (200 cases; T1/T3/T2/T3b 40 each; T4/T4b 20 each): 82.5% correct initially. Reading notes exposed two rule problems: (i) fragment direction had been inferred from fragment size rather than from `__keep` atom provenance; (ii) T4b had been routed to the whole-molecule path instead of normal RCU extraction. Both were corrected before a blind re-review of 110 cases, after which 184/200 = 92.0% were correct (95% CI 87.4–95.0).

Extension round (300 cases; T1/T3/T2/T3b 60 each; T4/T4b 30 each; disjoint record identifiers; labeled by a second annotator with organic chemistry background): 274/300 = 91.33% correct (95% CI 87.6–94.0); 12 too coarse, 14 wrong. Combined: 458/500 = 91.6% (95% CI 88.8–93.7); Fisher exact p = 0.87 between rounds; this test compares rates in independent samples and does not establish equivalence. Per-type combined: T3 99/100; T4b 49/50; T1 96/100; T4 46/50; T3b 87/100; T2 81/100.

Non-correct extension cases (n=26): 21 attributable to record noise or uninterpretable records (solvent listed as substrate, missing main substrate, implausible reaction); 5 rule-level (1.7%, 95% CI 0.7–3.8%): one multi-leaving-group center, one attachment-point error, three T4 cases with a clear leaving group. Per-case verdicts and notes are in Table S10; the 26 non-correct extension cases in Table S11. A formal inter-annotator κ on identical items is not available (the two rounds annotated disjoint samples).

## SI-5 G4 benchmark details

Data: high-confidence records, restricted to centers with a leaving group (`has_lg`), with records containing `[MOL:]` tokens removed: 161,755 train / 20,341 validation / 20,011 test. Same reaction rows are used for all six variants.

Variants: rcu; attr (rcu plus `[AT:HYB=...]`, `[AT:DCHI=...]`, `[AT:PKA=...]`, `[AT:ST=...]`; values: center hybridization; |Pauling electronegativity difference| between center and leaving-group attachment atom rounded to 0.1; element-based pKa bin (<0, 0–10, 10–20, 20–40, ≥40); number of heavy atoms within two bonds of the center in the RCU subgraph, capped at 9); atom (`[A:element degree aromaticity hybridization]` per subgraph atom); frag (normalized BRICS fragments of the subgraph, `[n*]` → `[*]`); char (characters of canonical subgraph SMILES); bpe (BPE trained on training-set subgraph SMILES; alphabet 42, 4,000 merges, vocabulary 4,048; Whitespace pre-tokenizer; target length p99 = 38, ceiling 40). Vocabulary budget: center tokens = top-4,000 training types; leaving-group tokens shared if frequency ≥2 (322); output vocabularies: rcu/attr/frag/bpe 4,329–4,335; atom 398–401; char 371–376. Input vocabulary: 53 characters including padding and unknown tokens. Target ceilings: rcu 12, attr 24, atom 40, frag 16, char 70, bpe 40.

Training: encoder–decoder Transformer, d=256, 8 heads, 3 encoder + 3 decoder layers, feed-forward 1,024, dropout 0.1, 7.9 M parameters; AdamW, lr 3×10⁻⁴, 2,000-step linear warm-up then cosine to zero; batch 256; label smoothing 0.05; 20 epochs; seeds 42/43/44; checkpoint selected by exact match on a fixed 4,000-example validation subset; single evaluation on full test (20,011).

Evaluation: exact match = sequence equality after truncating at EOS; token accuracy = matching positions / reference length (missing positions = error); reuse = fraction of predicted tokens not `<unk_rcu>`. Per-seed runs are in Table S4; efficiency S5; OOD S6; scaling S7; NLL/bits and derived quantities S8; matched whole-synthon/RCU vocabulary counts S13; run manifest S12. Only one BPE configuration (4,000 merges, vocabulary 4,048, Whitespace pre-tokenizer) was evaluated in G4; other subword tokenizers or merge settings were not exhaustively tuned. BPE merge sweep (exploration on 3,000 training subgraphs; mean token length): 200 merges 13.54; 400 12.99; 800 12.60; 1,400 12.38; 2,400 12.21; 4,000 ≈ 12.1 on the sample (11.86–11.91 on full train/test). Compression saturation motivated the 4,000-merge choice.

Data efficiency: fixed subsets 1%, 5%, 10%, 25%, 50% of the 161,755 training records; 8 epochs; seed 42; test n=8,000 (random_state=0); 1% (1,617 records) gave 0 exact match for every variant and no checkpoint. OOD: scaffold split (train 167,794; test 19,242) and time split (train 112,748; test 45,758); 20 epochs; seed 42; five variants (BPE not run). Model-size scaling: d=128, 256, 512 (3.36, 7.9, 20.5 M parameters for the RCU output vocabulary); 10 epochs; seed 42; five variants; test n=20,011.

## SI-6 Definition sensitivity

Table S3 reports all five definitions on the 499,592 tokenized instances: C (r=2 + functional groups; 11,363 types; 98.18% coverage at N≥3); r=1 (4,405 types; 99.31%); r=3 (30,046; 94.80%); FG-only to element fallback (40 types; 100%; top class `[EL:C]` 46.75%); topology-only (20,489; 96.81%). Agreement with C at instance level: r=1 44.2%, r=3 47.6%, FG-only 41.0%, topology-only 59.0%. Type/instance ratios: 0.0227, 0.0088, 0.0601, 0.0001, 0.0410.

The raw pool contained 503,161 attachment-bearing instances (336,945 unique synthons). Of these, 3,569 instances (2,961 unique structures) failed tokenization, leaving 499,592 instances and 333,984 unique synthons for the main vocabulary statistics. On the same 499,592 instances, whole-synthon units give 333,984 types (type/instance ratio 0.6685; 20,749 types with N≥3 covering 31.6%), versus 11,363 RCU types (ratio 0.0227; 3,852 types covering 98.2%). Collapsing the 333,984 unique synthons onto 11,363 RCU tokens gives a mean of 29.4 distinct synthons per token (median 1; 95th percentile 28; maximum 72,577 for `[FG:aryl@C]`; `[FG:aniline@N]` merges 19,909).

## SI-7 End-to-end pilot (not used as main evidence)

A pilot two-stage "product → reactants" experiment was run on a 60,000-reaction subset of the same `has_lg` training data (20 epochs, three decoder layers, 7.9 M parameters, seed 42; prefix variant prepends the RCU/LG token sequence before the reactant string, base generates reactant characters directly). Test evaluation on 4,000 examples with beam search (k=5) and RDKit-canonicalized reactant matching gave base top-1 15.42%, top-3 24.75%, top-5 26.50%; the prefix variant did not converge to non-zero exact match within 20 epochs (validation exact 0 throughout). Because the prefix target vocabulary was truncated to the top-4,000 center tokens and out-of-vocabulary prefix tokens appeared as `<unk>`, this pilot does not constitute a valid test of RCU-guided generation and is reported only for completeness; a dedicated study with full vocabulary, larger model and multiple seeds is left to future work.

## SI-8 Software and data deposit

Python 3.12; RDKit 2024.09.6; torch 2.8.0 (GPU runs) / 2.x (CPU); pandas 3.1.2; pyarrow 26.0.1; matplotlib 3.11.2; tokenizers 0.23.3. The public repository (https://github.com/chengyanwu-bhu/rcu-token, release v1.0.0) contains the code (data processing, RCU extraction, tokenization, model training, evaluation and `make_figures.py`), vocabularies, G4 datasets, evaluation JSON/CSV outputs, gold-standard tables, figure source data and a compact table of split assignments and T1–T5 labels for the 541,791 serialized reactions; the full deduplicated reaction table is available from the corresponding author and will be deposited at Zenodo upon acceptance. Seeds and versions are stated above. No proprietary or subscription database was used in this work.

## SI-9 Supplementary references

References cited in this SI follow the numbering of the main article: Lowe 2017 dataset [20], Lowe thesis [21], RDKit [22], RXNMapper [23], Murcko [24], Hugging Face tokenizers [25], Pauling [26], Vaswani [27], PyTorch [28].

# Graph-Based Network Intrusion Detection on TON_IoT

**CSE475 Machine Learning · Group 07 · Section 01 · East West University · Fall 2026**
**Track 1: Graph Neural Network** — hosts are nodes, network flows are edges, and the model classifies each flow.

| Member | Student ID |
|---|---|
| Mohammed Afnan Ahmad Bhuiyan | 2024-1-60-228 |
| Tawhid Hossain Tomal | 2023-1-60-197 |
| Naima Islam | 2022-3-60-215 |

---

## The idea

A typical intrusion detector judges each network flow on its own. Many attacks only show up in how machines connect — a scan is one host contacting many others. We build the traffic as a graph, with each host as a node and each flow as an edge, and train a graph neural network to classify the edges. The model sees both the flow's own features and the behaviour of the two hosts it connects.

## Research question

> Does a graph built from real host connections improve macro-F1 over a top-K feature-similarity graph on TON_IoT under the same split and training budget, and does any advantage hold for binary detection on source hosts unseen during training?

Ngo et al. (2025) reported that a feature-similarity graph beats real network links. No study has tested that claim on hosts the model has never seen. We do.

---

## Repository layout

```
Group7_UNSWNB15_CSE475/
├── README.md
├── code/
│   ├── task1/Group07_TONIoT_task1_eda.ipynb                     # EDA (A–H) + graph, leakage, label and split checks
│   ├── task2/
│   │   ├── Group07_TONIoT_task2_baselines.ipynb                   # 6 ML baselines, two protocols, full metrics
│   │   └── Group07_TONIoT_task2_proposed_model.ipynb              # First GNN: graph construction, model, first results
│   └── task3/
│       ├── Group07_TONIoT_task3_improvement_ablation.ipynb        # Ablation, Protocol B, 5-fold CV, McNemar, final model
│       └── Group07_TONIoT_task3_explainability.ipynb              # SHAP + LIME, one correct and one wrong prediction
├── report/
│   ├── task1/Group07_TONIoT_task1_report.pdf
│   ├── task2/Group07_TONIoT_task2_report.pdf
│   ├── task3/Group07_TONIoT_task3_report.pdf                    # Final report
│   └── presentation/Group07_TONIoT_final_presentation.pptx      # Final demonstration slides
├── related_work/
│   ├── Group07_TONIoT_related_work_table.pdf                     # Five-paper comparison + 22 references
│   └── papers/README.md                                          # Links to the five reviewed papers
└── models/
    ├── Group07_TONIoT_best.pth                                   # Final FlowGNN checkpoint (Protocol M): weights, config, input slices
    ├── Group07_TONIoT_preprocessor_M.pkl                         # Fitted preprocessing pipeline (training rows only)
    └── label_map.json                                            # Class index → class name
```

The repository keeps its original name; the dataset was changed from UNSW-NB15 to TON_IoT with faculty approval, so all files are named `Group07_TONIoT_…`.

---

## Dataset

**TON_IoT — network dataset**, Cyber Range and IoT Labs, UNSW Canberra (Moustafa, 2021). We use the training/testing subset, `train_test_network.csv`: **211,043 flows, 44 columns, 10 classes** (normal 50,000; eight attack types with 20,000 each; MITM 1,043). Worst class ratio **48 : 1**.

- Official source: https://research.unsw.edu.au/projects/toniot-datasets (folder `Train_Test_datasets`)
- The data is not stored in this repository.

### Why we changed dataset

Our first choice, UNSW-NB15, had a majority-to-minority ratio of 11,322 : 1 (Normal 600,079 vs Worms 53). On our faculty's advice we moved to TON_IoT, which the course brief lists for Track 1, keeps the source and destination IP columns needed for a host graph, and is far less imbalanced. The faculty approved the change on 17 October 2026.

---

## How to run

All notebooks are written for Kaggle and run on **CPU only** (Accelerator: None).

1. On Kaggle: **Create → New Notebook → File → Import Notebook**, and upload a notebook from `code/`.
2. **+ Add Input → Datasets**, and add a dataset containing `train_test_network.csv` (for example `ton-iot-network-intrusion-detection`).
3. **Save Version → Save & Run All**.

Every notebook finds the file by its columns and prints the split fingerprint **`70dd7b8009`**; the same splits are used in Tasks 2 and 3. Run times on Kaggle CPU: Task 1 ≈ 10 min, each Task 2 notebook ≈ 10 min, Task 3 ablation ≈ 1 h, Task 3 explainability ≈ 30 min. The ablation notebook saves the final model to `models/`.

Packages: pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost, torch, shap, lime (lime is installed automatically if missing).

---

## Rules every experiment follows

1. **Two evaluation protocols.** Each attack type in TON_IoT comes from a few specific machines, so a multiclass split by machine is impossible (Task 1, §P4). Multiclass results use a stratified flow-level 70/15/15 split after removing exact duplicates; binary (normal vs attack) results use a split where train, validation and test share no source host. The test set is used once, at the end.
2. **No identifiers as features.** `ts`, `src_ip`, `dst_ip`, `src_port`, `dst_port` are never model inputs. IPs only define graph nodes.
3. **The graph is built from training flows only.** Validation and test flows are added at evaluation time.
4. **Everything is fitted on training data only** — scalers, encoders, imputers — and refitted inside every cross-validation fold.
5. **Macro-F1 and per-class recall** are the headline metrics, with weighted F1 reported for comparison with published work.
6. **Label quality is checked.** Known ToN-IoT labelling artefacts (Raskovalov et al., 2022) are measured and their effect tested.

---

## Related work

Five core papers (full review with 22 references in `related_work/`):

| Paper | Role in our review |
|---|---|
| E-GraphSAGE (Lo et al., 2022) | Method blueprint; comparison target (ToN-IoT multiclass weighted F1 0.87) |
| Raskovalov et al. (2022) | ToN-IoT labelling errors; cleaning moved accuracy 0.87 → 0.97 |
| TKSGF (Ngo et al., 2025) | Opposing hypothesis: similarity graph beats real topology |
| DIGNN-A (Liu & Guo, 2025) | Alternative design: dynamic, line-graph GNN |
| REAL-IoT (Zhan et al., 2025) | Published GNN scores do not transfer to new data |

Full review: `related_work/Group07_TONIoT_related_work_table.pdf`.

---

## Results

### Final model: FlowGNN (Task 3)

Neighbourhood means over the real host graph (1 and 2 hops, source and destination) and a top-K similarity graph are computed once; each of the seven input views has its own encoder (Linear → ReLU → LayerNorm, 128 units); context dropout hides a graph view for 30% of flows in training; an MLP head classifies the flow. Final configuration T4: host + similarity graph, 2 hops, hidden 128, no class weights.

| Model | Protocol M macro-F1 | Protocol M weighted F1 | Protocol B macro-F1 (unseen hosts) |
|---|---|---|---|
| XGBoost (best baseline) | 0.9509 | 0.9794 | 0.9872 |
| Task 2 GNN (first model) | 0.6262 | 0.6708 | 0.4122 |
| **FlowGNN (final, T4)** | **0.9806** | **0.9932** | **0.9964** |
| E-GraphSAGE (Lo et al., 2022), ToN-IoT random 70/30 | — | 0.87 | — |

### Ablation (Protocol M, test macro-F1)

| Step | Change | Test macro-F1 |
|---|---|---|
| G0 | Same network, no graph | 0.9238 |
| G1 | + real host graph, 1 hop | 0.9785 |
| G4 | Similarity graph instead of host graph | 0.9300 |
| G5 | Host + similarity graph | 0.9786 |
| T4 | + hidden 128, no class weights (final) | 0.9806 |

The real host graph is the source of the gain (+0.055 over no graph) and beats the similarity graph on both protocols (0.978 vs 0.930; 0.999 vs 0.988 on unseen hosts), so the research question is answered: real topology helps, also on machines never seen in training.

### Cross-validation and significance

| | XGBoost | FlowGNN |
|---|---|---|
| 5-fold CV, Protocol M (macro-F1) | 0.9525 ± 0.0014 | 0.9826 ± 0.0018 |
| 5-fold CV, Protocol B (macro-F1) | 0.8119 ± 0.2217 | 0.8216 ± 0.2182 |

McNemar's test, FlowGNN vs XGBoost: Protocol M χ² = 288.0, p = 1.4 × 10⁻⁶⁴; Protocol B χ² = 117.8, p = 1.9 × 10⁻²⁷ (both significant, α = 0.05).

### Explainability

SHAP attributes 63% of decisions to graph context and 37% to the flow's own features. The most confident error (a scanning flow predicted as XSS) is driven 79% by the source host's profile, which also sends XSS traffic. LIME agrees on that driver. Full analysis: `report/task3/`.

---

## Project status

| Task | Content | Status |
|---|---|---|
| Task 1 | EDA, five-paper review, research gap, research question | ✅ Complete |
| Task 2 | Baselines, host-graph construction, GNN model + explanation, first results | ✅ Complete |
| Task 3 | Improvement and ablation, 5-fold CV, McNemar test, SHAP + LIME, final report | ✅ Complete |

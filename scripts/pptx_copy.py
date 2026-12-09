"""English copy dictionary for the presentation file builder."""

FOOTER_TEXT = (
    "Diabetes 130-US Hospitals (UCI ID 296)  |  Data Science Term Project"
)
SLIDE_LABEL = "Slide"
OUT_FILENAME = "presentation.pptx"
PART_LABELS = ["1 Data", "2 Prep", "3 Models", "4 Results"]

COPY = {
    "s01_badge": "DATA SCIENCE TERM PROJECT  |  UCI ML REPOSITORY ID 296",
    "s01_title": (
        "30-Day Hospital Readmission\n"
        "Prediction in Diabetic Patients"
    ),
    "s01_subtitle": (
        "Exploratory Analysis, Zero-Leakage Preprocessing, Synthetic Data "
        "Generation & Comparative\n"
        "Evaluation of Three ML Paradigms (Perceptron, LightGBM, TabNet)"
    ),
    "s01_kpis": [
        ("101,766", "Encounters (71,518 Patients)"),
        ("42 -> 154", "Feature Transformation"),
        ("1 : 7.96", "Class Imbalance"),
        ("3 Models", "Perceptron · LightGBM · TabNet"),
    ],
    "s01_roles": [
        (
            "Ümit — Oral Presenter",
            "Data Audit, MICE & Synthetic Data (Phases 1–3)",
        ),
        (
            "Ertuğrul — Code Defense 1",
            "Preprocessing, MVI, Perceptron & LightGBM (Optuna)",
        ),
        (
            "Yunus Emre — Code Defense 2",
            "TabNet Architecture, Attention Masks & 6 Plots",
        ),
    ],
    "s01_notes": (
        "Good morning Professor, I am Ümit. Today I will present our "
        "project predicting 30-day hospital readmission risk in diabetic "
        "patients. After the presentation, Ertuğrul and Yunus Emre will "
        "handle the live code defense."
    ),
    "s02_kicker": "Part 1 · Understanding the Data",
    "s02_title": "101,766 Encounters Audited Down to 42 Clean Features",
    "s02_funnel_title": "Feature Reduction Funnel",
    "s02_funnel_steps": [
        ("50 Raw", "All UCI Columns"),
        ("47 Features", "-2 IDs, -1 Target"),
        ("42 Clean", "-weight, -4 Zero-Var"),
    ],
    "s02_cards": [
        (
            "Clinical Problem & UCI Source",
            "30-day readmission (<30) drives mortality and hospital costs. "
            "UCI ID 296 (Strack et al., 2014): 101,766 encounters across "
            "130 US hospitals (71,518 unique patients).",
        ),
        (
            "Domain Rule ('None' != Missing)",
            "In A1C & glucose labs, 'None' means 'test not ordered'—kept "
            "as a valid category. Only '?' and invalid codes became NaN.",
        ),
        (
            "Rubric Fit & Data Scale",
            "80.95% categorical, 6.00% total NaN (2.72% natural + systematic "
            "MCAR), 1:7.96 imbalance—surpassing >=20 feat, >=5% NaN, >=1:3.",
        ),
    ],
    "s02_tbl_title": (
        "8 Numeric Features — Descriptive Profile (n = 101,766)"
    ),
    "s02_tbl_headers": [
        "Feature",
        "Min",
        "Med",
        "Mean",
        "Raw Max",
        "P99 Cap",
    ],
    "s02_tbl_note": (
        "P99 Cap column previewed here; full P01–P99 outlier clipping "
        "shown on Slide 5."
    ),
    "s02_notes": (
        "Our dataset contains 101,766 real clinical encounters across "
        "71,518 unique patients from 130 US hospitals. From 50 raw "
        "columns, excluding 2 IDs (encounter_id, patient_nbr) and the "
        "target (readmitted) yields 47 features; dropping weight and "
        "4 zero-variance constant drug columns leaves 42 clean features."
    ),
    "s03_kicker": "Part 1 · Understanding the Data",
    "s03_title": (
        "1:7.96 Imbalance Breaks Accuracy; Only 'weight' Exceeds 50%"
    ),
    "s03_l_kpi": "88.84%",
    "s03_l_sub": "ACCURACY TRAP",
    "s03_l_title": "Why We Rejected Accuracy",
    "s03_l_body": (
        "A dummy majority model scores 88.84% while missing all 11,357 "
        "returning patients. We optimize Macro F1, ROC-AUC, PR-AUC & Recall."
    ),
    "s03_r_kpi": "96.86%",
    "s03_r_sub": "WEIGHT DROPPED",
    "s03_r_title": "Zero-Variance & Missingness Audit",
    "s03_r_body": (
        "Only weight exceeded the 50% drop rule; 4 constant drug columns "
        "were removed on X_train only, leaving 42 clean features."
    ),
    "s03_notes": (
        "On the left, classes are imbalanced at 1:7.96, which makes "
        "Accuracy misleading. On the right, we clarify the exact column "
        "funnel: 50 raw columns -> 47 after excluding 2 IDs and the "
        "target -> 42 clean features after dropping weight (96.86% NaN) "
        "and 4 zero-variance constant medication columns on X_train only."
    ),
    "s04_kicker": "Part 1 · Understanding the Data",
    "s04_title": (
        "Classes Overlap Linearly, While Prior Visits Multiply Risk 4.3x"
    ),
    "s04_l_kpi": "r = 0.47",
    "s04_l_sub": "HEAVY OVERLAP",
    "s04_l_title": "Linear Boundary Is Insufficient",
    "s04_l_body": (
        "Longer stays correlate with more medications, yet classes heavily "
        "overlap—motivating non-linear tree and deep attention models."
    ),
    "s04_r_kpi": "4.3x",
    "s04_r_sub": "RISK JUMP",
    "s04_r_title": "Prior Inpatient History Leads",
    "s04_r_body": (
        "30-day readmission rises monotonically from 8.4% (0 prior visits) "
        "to 36.4% (5+ visits)—our strongest clinical predictor."
    ),
    "s04_notes": (
        "The scatterplot shows hospital stay length correlates with "
        "medication count (r = 0.47), yet classes overlap heavily, "
        "motivating non-linear tree and deep neural models. On the right, "
        "patients with 5+ prior inpatient visits face a 36.4% readmission "
        "rate versus 8.4% for zero prior visits."
    ),
    "s05_kicker": "Part 2 · Step-by-Step Preprocessing Pipeline",
    "s05_title": (
        "Zero-Leakage Pipeline: 50 Raw Columns to 154 Scaled Inputs"
    ),
    "s05_tbl_headers": ["Stage", "Before", "Action Taken", "After"],
    "s05_tbl_rows": [
        [
            "1. Cleaning",
            "50 raw, 0 duplicates",
            "Drop weight + 4 zero-variance",
            "42 clean features",
        ],
        [
            "2. Split",
            "101,766 rows (71,518 pts)",
            "Stratified 80/20 split upfront",
            "81,412 Train / 20,354 Test",
        ],
        [
            "3. Outliers",
            "Lab max=132, Emerg max=76",
            "P01–P99 clipping (no row drop)",
            "Lab max=85, Emerg max=3",
        ],
        [
            "4. Encoding",
            "42 mixed features",
            "Cat 'Missing' + TargetEnc + OHE + Scale",
            "154 scaled features",
        ],
        [
            "5. Imputation",
            "6.00% NaN (scaled space)",
            "MICE (Ridge) across 154 features",
            "0% NaN (model-ready)",
        ],
    ],
    "s05_chart_lbl": "P01–P99 Tail Clipping (Preserving High-Risk Patients)",
    "s05_leak_title": "Zero Data Leakage & Duplicate Audit",
    "s05_leak_body": (
        "• Confirmed 0 full duplicate rows & 0 duplicate encounter_id "
        "across 101,766 encounters (71,518 unique patients).\n"
        "• Stratified 80/20 split first (20,354 test locked); P01–P99 "
        "bounds, 5-Fold TargetEncoder, OHE, StandardScaler & MICE fitted "
        "strictly on 81,412 X_train rows."
    ),
    "s05_notes": (
        "On the left is our exact audit trail: we verified 0 full "
        "duplicate rows and 0 duplicate encounter_id across 101,766 "
        "encounters and 71,518 unique patients. Notice that 16,773 "
        "patients have repeat encounters under encounter-level split "
        "(future extension: StratifiedGroupKFold on patient_nbr). For "
        "42 -> 154 encoding: 5 high-cardinality features use 5-Fold "
        "TargetEncoder + StandardScaler, 29 low-cardinality use "
        "OneHotEncoder, and 8 numeric features use QuantileClipper + "
        "StandardScaler + MICE."
    ),
    "s06_kicker": "Part 2 · Step-by-Step Preprocessing Pipeline",
    "s06_title": "Structured Missingness Favors MICE — Cutting RMSE by 15.7%",
    "s06_l_chart": (
        "A. Missingness Structure (missingno Heatmap & Dendrogram)"
    ),
    "s06_r_chart": "B. MVI Benchmark (28,230 Masked Ground-Truth Cells)",
    "s06_l_kpi": "6.00%",
    "s06_l_sub": "TOTAL NaN -> 0%",
    "s06_l_title": "Structured Clinical Reporting Clusters",
    "s06_l_body": (
        "Diagnosis codes (diag_1/2/3) and admission/discharge fields "
        "cluster together—confirming non-random clinical structure.\n"
        "Natural missingness (2.72%) + systematic MCAR gave 28,230 masked "
        "cells for fair MVI evaluation."
    ),
    "s06_r_kpi": "-15.7%",
    "s06_r_title": "RMSE REDUCTION — MICE (RIDGE) SELECTED",
    "s06_r_body": (
        "Models inter-feature clinical correlations via Ridge regression "
        "(MAE 0.6203), eliminating all missing cells."
    ),
    "s06_notes": (
        "The missingno heatmap and dendrogram show structured clinical "
        "missingness clusters. On 28,230 masked cells, MICE (Ridge) "
        "achieved 0.8711 RMSE—a 15.7% error reduction over SimpleImputer "
        "(1.0328) and outperformed KNNImputer (0.9899)."
    ),
    "s07_kicker": "Part 2 · Step-by-Step Preprocessing Pipeline",
    "s07_title": (
        "Synthetic Data Retains 98.5% Clinical Signal (Phase 3 Benchmark)"
    ),
    "s07_l_chart": "A. Marginal Distributions (Real vs. SMOTE vs. CTGAN)",
    "s07_r_chart": (
        "B. Correlation Error Matrix (SMOTE 0.018 vs. CTGAN 0.159)"
    ),
    "s07_l_title": "SMOTE vs. CTGAN (Evaluated on X_train Only)",
    "s07_l_body": (
        "• SMOTE (2s): Preserves marginal distributions (1-KS = 0.89) "
        "and correlations (0.018 MAE) tightly and fast.\n"
        "• CTGAN (291s): Deep generative network without copying real "
        "rows—stronger patient privacy."
    ),
    "s07_r_kpi": "98.5%",
    "s07_r_title": "TSTR Clinical Utility Proof",
    "s07_r_body": (
        "100% synthetic training hit 0.6639 ROC-AUC on untouched real "
        "test patients vs. 0.6739 TRTR baseline."
    ),
    "s07_bridge": (
        "Final Models (Phases 4–5): Real X_train + class weights "
        "(no 154-D SMOTE noise)"
    ),
    "s07_notes": (
        "We benchmarked k-NN-based SMOTE against deep CTGAN on X_train "
        "only. SMOTE excels in distribution (1-KS = 0.89) and correlation "
        "fidelity (0.018 MAE in 2s), while CTGAN offers privacy by never "
        "interpolating real rows. Under Train-on-Synthetic Test-on-Real "
        "(TSTR), synthetic training achieved 0.6639 ROC-AUC—98.5% of "
        "the 0.6739 TRTR baseline. Final Phase 4-5 models trained on real "
        "X_train with cost-sensitive class weights."
    ),
    "s08_kicker": "Part 3 · Algorithms & Preprocessing Impact",
    "s08_title": "Three Distinct Paradigms Trained on 154 Scaled Features",
    "s08_pros_lbl": "Strengths",
    "s08_cons_lbl": "Limitations",
    "s08_specs": [
        (
            "LINEAR BASELINE",
            "1. Perceptron (Linear)",
            "Separates patients with a single linear hyperplane—quantifying "
            "the exact baseline gain from scaling and non-linear modeling.",
            "Imbalance Setup: Real X_train · class_weight='balanced'",
            "• Trains in under 1 second.\n"
            "• Balanced class weights catch 56.2% of returning patients.",
            "• Cannot capture non-linear feature interactions.\n"
            "• High false-alarm rate (39.7% FPR).",
        ),
        (
            "RANKING LEADER",
            "2. LightGBM (Optuna GBDT)",
            "Builds sequential gradient-boosted trees where each tree "
            "corrects prior residuals; tuned via 5-fold Optuna CV.",
            "Imbalance Setup: Real X_train · scale_pos_weight=4.982 (Optuna)",
            "• Highest ROC-AUC (0.6725) and Macro F1 (0.5834).\n"
            "• Cleanly filters healthy discharges (89.1% specificity).",
            "• Conservative positive calls (28.8% recall).\n"
            "• No sequential per-instance attention masks.",
        ),
        (
            "SAFETY GATE",
            "3. TabNet (Deep Attention)",
            "Deep tabular architecture using 3 sequential attention steps "
            "and entmax masks to select key clinical features per patient.",
            "Imbalance Setup: Real X_train · weights=1 (Nd16/Na16, 3 Steps)",
            "• Highest sensitivity: catches 61.2% of readmissions.\n"
            "• Built-in interpretable feature attention masks.",
            "• Slower training than tree ensembles.\n"
            "• Trades higher false positives for maximum patient recall.",
        ),
    ],
    "s08_notes": (
        "Here is the intuition behind our three paradigms, all trained on "
        "real X_train with cost-sensitive weights: Perceptron draws a "
        "fast linear boundary; LightGBM uses Optuna-tuned "
        "gradient-boosted trees for top overall ranking and F1; TabNet "
        "applies sequential attention over 3 decision steps to maximize "
        "recall while staying interpretable."
    ),
    "s09_kicker": "Part 3 · Algorithms & Preprocessing Impact",
    "s09_title": (
        "Preprocessing Lifts Recall 91x on Perceptron & 19x on LightGBM"
    ),
    "s09_chart_lbl": "Raw Data vs. Full Preprocessing & Tuning Impact",
    "s09_chart_note": (
        "*TabNet excluded from raw baseline: requires encoded & imputed "
        "inputs"
    ),
    "s09_l_kpi": "91x",
    "s09_l_sub": "RECALL GAIN",
    "s09_l_title": "Perceptron: 0.6% -> 56.2% Recall",
    "s09_l_body": (
        "Raw data acted like a coin flip (0.503 AUC, 0.6% recall). Full "
        "preprocessing lifted ROC-AUC to 0.620 and boosted recall 91-fold."
    ),
    "s09_r_kpi": "19x",
    "s09_r_sub": "RECALL GAIN",
    "s09_r_title": "LightGBM: +9.8 Macro F1 & 28.8% Recall",
    "s09_r_body": (
        "Raw 0.689 AUC caught only 1.5% of returns. Pipeline + Optuna "
        "traded -0.017 AUC (-0.023 PR-AUC) for 0.583 Macro F1 & 19x recall."
    ),
    "s09_notes": (
        "This experiment proves why our Phase 1–2 pipeline is essential. "
        "On untouched test patients, raw Perceptron caught only 0.6% "
        "of readmissions; preprocessing boosted recall 91x to 56.2%. "
        "Raw LightGBM collapsed to 1.5% recall despite 0.689 AUC, "
        "whereas our pipeline + Optuna lifted Macro F1 by +9.8 points "
        "and raised recall 19x."
    ),
    "s10_kicker": "Part 4 · Model Evaluation & Comparison",
    "s10_title": (
        "LightGBM Leads Ranking (0.6725 AUC); TabNet Leads Recall (61.2%)"
    ),
    "s10_chart_lbl": (
        "ROC-AUC & Precision-Recall Curves (20,354 Untouched Test Patients)"
    ),
    "s10_tbl_headers": [
        "Model",
        "Macro F1",
        "Weighted F1",
        "ROC-AUC",
        "PR-AUC",
        "Recall (+)",
        "Specificity (-)",
        "Key Strength",
    ],
    "s10_models": [
        ("Perceptron (Linear Baseline)", "Fast linear reference"),
        ("LightGBM (Optuna GBDT)", "Ranking & F1 leader"),
        ("TabNet (Deep Attention)", "Patient recall leader"),
    ],
    "s10_notes": (
        "All mandatory metrics evaluated on the untouched 20,354-patient "
        "test set. On imbalanced PR-AUC (baseline 11.2%), LightGBM leads "
        "at 0.2246—nearly double random chance—while TabNet dominates "
        "clinical recall at 61.2%."
    ),
    "s11_kicker": "Part 4 · Model Evaluation & Comparison",
    "s11_title": (
        "Error Profiles: LightGBM Minimizes Alarms, TabNet Catches 61.2%"
    ),
    "s11_chart_lbl": (
        "Row-Normalized Confusion Matrices (20,354 Real Test Patients)"
    ),
    "s11_cards": [
        (
            "56.2%",
            "PERCEPTRON RECALL",
            "Catches over half of returns, but linear boundary creates "
            "39.7% false alarms.",
        ),
        (
            "89.1%",
            "LIGHTGBM SPECIFICITY",
            "Keeps false alarms lowest (10.9%), but misses 71.2% of "
            "returning patients alone.",
        ),
        (
            "61.2%",
            "TABNET RECALL LEADER",
            "Flags 61 of every 100 returning patients—our safest "
            "clinical screening gate.",
        ),
    ],
    "s11_notes": (
        "Normalized confusion matrices highlight the clinical trade-off: "
        "LightGBM preserves specificity at 89.1%, while TabNet doubles "
        "readmission detection from 28.8% to 61.2%."
    ),
    "s12_kicker": "Part 4 · Model Evaluation & Comparison",
    "s12_title": (
        "TabNet & LightGBM Independently Converge on the Same Drivers"
    ),
    "s12_chart_lbl": (
        "TabNet Step Attention Masks (Left) vs. LightGBM Split Gain (Right)"
    ),
    "s12_l_title": "4 Shared Top Clinical Drivers",
    "s12_l_pills": [
        "number_inpatient",
        "discharge_disposition",
        "diag_1/2/3",
        "num_lab_procedures",
    ],
    "s12_l_body": (
        "Ranked highest by both deep attention masks and GBDT tree splits."
    ),
    "s12_r_title": "Confirms Slide 4 EDA — Not a Black Box",
    "s12_r_body": (
        "Agreement across two completely independent model families proves "
        "genuine clinical signal rather than dataset artifacts."
    ),
    "s12_notes": (
        "Our models are not black boxes. Both TabNet attention masks "
        "and LightGBM tree splits independently prioritize "
        "number_inpatient, discharge disposition, diagnosis codes, and "
        "lab count—aligning directly with our Slide 4 EDA."
    ),
    "s13_kicker": "Part 4 · Deep Learning Training Diagnostics",
    "s13_title": (
        "Early Stopping at Epoch 10 Blocks Overfitting (Val AUC = 0.6743)"
    ),
    "s13_chart_lbl": "TabNet Training vs. Validation Convergence",
    "s13_l_kpi": "0.6368",
    "s13_l_sub": "MIN VAL LOSS · E10",
    "s13_l_title": "Preventing Overfitting",
    "s13_l_body": (
        "Training loss keeps dropping while validation loss hits its "
        "minimum at Epoch 10 and turns upward—triggering early stopping."
    ),
    "s13_r_kpi": "0.6743",
    "s13_r_sub": "PEAK VAL AUC · E10",
    "s13_r_title": "Optimal Checkpoint Restored",
    "s13_r_body": (
        "Validation ROC-AUC peaks at the exact same Epoch 10; those "
        "optimal weights were automatically restored for final testing."
    ),
    "s13_notes": (
        "We monitored TabNet training vs validation loss to prevent "
        "overfitting. Validation loss hits its minimum (0.6368) and Val "
        "AUC peaks at 0.6743 at Epoch 10, where early stopping saved "
        "our final checkpoint."
    ),
    "s14_kicker": "PART 4 · CONCLUSION & CLINICAL DEPLOYMENT",
    "s14_title": (
        "Two-Stage Hybrid Workflow: Screen with TabNet, Triage with LightGBM"
    ),
    "s14_s1_pill": "STAGE 1 · SAFETY GATE",
    "s14_s1_hero": "61.2% Recall",
    "s14_s1_body": (
        "Applied to every diabetic patient before discharge to catch "
        "likely 30-day readmissions—prompting physicians to review "
        "medication changes and A1C follow-up."
    ),
    "s14_s2_pill": "STAGE 2 · RESOURCE TRIAGE",
    "s14_s2_hero": "89.1% Spec. · 0.6725 AUC",
    "s14_s2_body": (
        "Ranks flagged patients with our highest PR-AUC (0.2246), "
        "focusing limited home-care nurses and follow-up calls on the "
        "highest-priority risk tier."
    ),
    "s14_team": [
        (
            "Ümit — Oral Presenter",
            "Data Audit, MICE & Synthetic Data (Phases 1–3)",
        ),
        (
            "Ertuğrul — Code Defense 1",
            "Preprocessing, MVI, Perceptron & LightGBM (Optuna)",
        ),
        (
            "Yunus Emre — Code Defense 2",
            "TabNet Architecture, Attention Masks & 6 Plots",
        ),
    ],
    "s14_closing": (
        "Thank you for listening! Ready for your questions and live code "
        "defense.  |  Slide 14 / 14"
    ),
    "s14_notes": (
        "In summary, we recommend a two-stage clinical workflow: TabNet "
        "screens at discharge so high-risk patients are not missed, and "
        "LightGBM prioritizes limited follow-up resources. Thank you—we "
        "are ready for your questions and live code defense!"
    ),
}

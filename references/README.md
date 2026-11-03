# References

This folder contains the literature reviewed for the Hydraulic Condition Monitoring project.

The papers listed below use the UCI Condition Monitoring of Hydraulic Systems dataset or are directly relevant to the evaluation design of this project.

## 1. Sohn et al. (2026)

**Title:** Physics-Informed Feature Engineering and Block-Aware Evaluation for the Condition Monitoring of Hydraulic Systems Benchmark

**Authors:** Gerald Canaan Sohn, Junfeng Bao, Fanghua Ning, Zhe Yang

**Journal:** Journal of Engineering Research

**DOI:** https://doi.org/10.1016/j.jer.2026.09.030

**Relevance to this project:**
- Uses the same UCI hydraulic systems dataset.
- Uses 136 statistical features derived from 17 sensor channels.
- Uses Random Forest and other tree-based models.
- Compares stratified evaluation with block-aware evaluation.
- Strongly related to RQ1 about whether ordinary random splitting gives overly optimistic performance.
- Their blocks are based on three large cooler-condition blocks, while this project defines finer consecutive runs using all four component settings.

---

## 2. Asuquo (2025)

**Title:** Enhancing Hydraulic System Reliability via XGBoost-Based Predictive Maintenance

**Author:** Anthony Asuquo

**DOI:** https://doi.org/10.26434/chemrxiv-2025-4b395

**Relevance to this project:**
- Uses the same UCI dataset.
- Uses XGBoost with engineered features.
- Uses a conventional stratified train/test evaluation.
- Useful as a comparison with the XGBoost experiments planned in this project.

---

## 3. Kokate et al. (2026)

**Title:** Condition Monitoring of Hydraulic Systems Using Multi-output Classification Convolutional Neural Networks

**Authors:** Mahak Kokate, Tarun Kumar, Pavan Kumar Kankar, Ankur Miglani

**Publication:** Proceedings of the UNIfied Conference of DAMAS, IncoME VIII and TEPEN Conferences, Mechanisms and Machine Science, Vol. 185, pp. 371–384

**DOI:** https://doi.org/10.1007/978-3-031-95963-9_27

**Relevance to this project:**
- Uses the same hydraulic condition-monitoring dataset.
- Uses a multi-output CNN for fault classification.
- Useful as a deep-learning baseline for the planned CNN experiments.
- Reported overall classification accuracy is approximately 98.5%.

---

## 4. Zhang and Ji (2026)

**Title:** Deep Domain Adaptation for Cross-Condition Fault Diagnosis in Hydraulic Systems under Data Scarcity

**Link:** https://scirp.org/journal/paperinformation?paperid=152184

**Relevance to this project:**
- Uses the same hydraulic systems benchmark.
- Focuses on generalization across different operating conditions.
- Uses a CNN with domain adaptation.
- Related to the broader generalization questions in RQ3 and RQ4.

---

## 5. Alenany, Helmi, and Nasef (2021)

**Title:** Comprehensive Analysis for Sensor-Based Hydraulic System Condition Monitoring

**Link:** https://thesai.org/Publications/ViewPaper?Code=ijacsa&Issue=6&SerialNo=15&Volume=12

**Relevance to this project:**
- Uses the same UCI dataset.
- Uses Random Forest with engineered statistical features.
- Reports classification accuracy above 99% for several targets.
- Uses a conventional random train/test split.
- Important motivation for RQ1 because the project investigates whether random splitting inflates performance.

---

## 6. Bui Thanh (2026)

**Title:** Blockwise Joint Conformal Prediction for Simultaneous Multi-Component Condition Monitoring of Hydraulic Systems

**Link:** https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7264679

**Relevance to this project:**
- Uses the same UCI dataset.
- Uses fault-combination-based blocks.
- Closely related to RQ3.
- Main focus is conformal prediction and uncertainty rather than ordinary classification accuracy.

---

## 7. Li et al. (2025)

**Title:** Multi-Sensor Data Fusion and Vibro-Acoustic Feature Engineering for Health Monitoring and Remaining Useful Life Prediction of Hydraulic Valves

**Link:** https://www.mdpi.com/1424-8220/25/20/6294

**Relevance to this project:**
- Uses the same hydraulic systems dataset.
- Uses engineered features and Random Forest.
- Uses random train/test evaluation.
- Useful as another example of strong performance under conventional splitting.

---

## 8. Yildirim, Franco-Pereira, and Lillo (2025)

**Title:** Condition Monitoring and Multi-Fault Classification of Hydraulic Systems Using Multivariate Functional Data Analysis

**Link:** https://pmc.ncbi.nlm.nih.gov/articles/PMC11729634/

**Relevance to this project:**
- Uses the same UCI hydraulic dataset.
- Compares several classifiers including Random Forest, SVM, and nearest-neighbor methods.
- Uses a 70/30 train/test split.
- Useful as a conventional classification baseline.

---

## Dataset

The original dataset is:

Helwig, N., Pignanelli, E., & Schütze, A.  
**Condition Monitoring of Hydraulic Systems**  
UCI Machine Learning Repository  
DOI: 10.24432/C5CW21

Official dataset page:

https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems

The original raw sensor files are not stored in this repository. They should be downloaded from the official UCI source.

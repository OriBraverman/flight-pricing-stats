# Empirical Analysis of Airline Dynamic Pricing: Cross-Sectional Inference & Sequential Decision Rules

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the complete statistical analysis, dataset, Jupyter notebook, figure generation scripts, and LaTeX manuscript for an empirical investigation of domestic Indian flight pricing dynamics.

**GitHub Repository:** [https://github.com/OriBraverman/flight-pricing-stats.git](https://github.com/OriBraverman/flight-pricing-stats.git)

---

## Overview

Airfare dynamic pricing algorithms introduce significant price volatility over time, turning ticket purchasing timing into a complex decision under uncertainty. Analyzing an empirical dataset of **$N = 300,153$ domestic Indian flight observations** across 1,561 unique flight codes and 50 departure lead days, this project establishes a statistical framework to model fare trajectories, quantify carrier strategy variance, evaluate sequential decision rules, and model surge probability.

> **Methodological Note on Data Framing:**  
> This study is explicitly structured as a **cross-sectional empirical analysis of average fare pricing curves relative to departure lead time**, rather than longitudinal single-flight tracking over time. Because the dataset aggregates 300,153 cross-sectional listings without continuous flight-level timestamps, all inferences describe population-level pricing distributions conditioned on departure horizon ($t = \text{days\_left}$), carrier brand, route, and cabin class.

The project integrates parametric, non-parametric, sequential, and machine learning methods:
- **Large-Sample Effect-Size Inference:** Complementing Welch's $t$-tests and asymptotic Mann-Whitney $U$ tests with monetary confidence intervals ($95\%$ CIs) and standardized effect sizes ($d, r_{rb}$) to address sample overpowering.
- **Polynomial Booking Horizon Optimization:** Estimating quadratic cost-minimizing booking horizons $t^*$ with 95% Delta Method Confidence Intervals for Economy and Business cabins.
- **Welch's ANOVA Variance Component Decomposition:** Partitioning log-fare variance across carrier brand identity vs. route origin-destination categories under heteroscedasticity.
- **Sequential Decision Systems:** Conducting a simulation study of Abraham Wald's Sequential Probability Ratio Test (SPRT) on synthetic i.i.d. fare streams with strict boundary stopping rules.
- **Dynamic Logistic Surge Risk Model:** Estimating Economy-class upper-quartile fare surge risk using maximum likelihood logistic regression with exact Odds Ratios and confidence intervals.

---

## Key Findings

### 1. Booking Horizon Optimization & Regression Modeling
- **Optimal Booking Windows ($t^*$):** Differentiating fitted quadratic price curves yields cost-minimizing lead times of **38.61 days** ($95\%$ Delta CI: $[38.42, 38.79]$ days) for Economy class and **34.42 days** ($95\%$ Delta CI: $[33.08, 35.75]$ days) for Business class.
- **Controlled Multiple Regression:** Confounder-neutralized regression achieves **$R^2 = 92.23\%$** (**$R^2_{\text{CV}} = 92.19\% \pm 0.06\%$**, **$\text{RMSE}_{\log} = 0.3103$**).
- **Generalized Likelihood Ratio Test (GLRT):** Nested model comparison on $\log(\text{price})$ confirms control variable necessity ($\Lambda = 78,717.20, df = 37, p < 0.0001$).
- **Cabin Interaction Dynamics:** Evaluating the structural non-zero carrier subset (Air India & Vistara, $N = 208,751$) yields a statistically significant interaction ($\hat{\beta}_3 = +0.0809, \text{SE} = 0.0036, t = 22.65, p < 0.0001, 95\%\text{ CI: } [0.0739, 0.0879]$).

### 2. Effect Sizes & Variance Components
- **Standardized Effect Sizes:** Cross-sectional cabin comparisons demonstrate substantial effect magnitudes: Cohen's **$d = 4.70$** (log scale), Cohen's **$d = 5.84$** (raw scale), **$\eta^2 = 0.2971$**, and Rank-Biserial correlation **$r_{rb} = -0.9994$** ($U = 1.9314 \times 10^{10}$, asymptotic $p < 0.0001$).
- **Variance Component Shares:** Welch's ANOVA demonstrates that carrier identity accounts for **36.1% of total** log-fare variance ($76.93\%$ of decomposed component variance, $F = 42,059.66, p < 0.0001$), whereas route origin-destination categories account for $\text{ICC}_{\text{route}} = 1.84\%$.

### 3. Sequential Decision Engine & Classification
- **Single-Stream SPRT Simulation:** Under production settings ($\Delta\mu = 2.1834 \text{ log units}$), Wald's SPRT simulation achieves an Average Sample Number of **$\text{ASN} = 2.89$** observations (compared to theoretical fixed-sample requirement $N_{\text{fixed}} \approx 1.96$). Under tighter calibration ($\delta = 0.2$), $\text{ASN} = 167.57$.
- **Decision Tree Classifier:** Supervised classification on held-out test data achieves **94.10% Accuracy**, **91.16% Sensitivity**, **97.02% Specificity**, and an empirical **ROC AUC of 0.9651**.

### 4. Dynamic Logistic Surge Risk Model (Economy Class)
- **Economy Surge Model ($N = 206,666$):** Modeling upper-quartile Economy fare surge risk ($Y = 1$ if price $> \text{INR } 6,802$) yields:
  - **Full-Service Carriers (Air India / Vistara):** $\text{OR} = 3.2091$ ($\hat{\beta} = +1.1660, z = 82.49, p < 0.0001, 95\%\text{ CI: } [3.1214, 3.2993]$)
  - **Departure Lead Days (\texttt{days\_left}):** $\text{OR} = 0.8693$ ($13.1\%$ odds reduction per additional lead day, $p < 0.0001$)
  - **Non-Stop Direct Flights (\texttt{is\_direct}):** $\text{OR} = 0.0975$ ($\hat{\beta} = -2.3283, z = -67.18, p < 0.0001, 95\%\text{ CI: } [0.0911, 0.1043]$)
  - **Flight Duration:** $\text{OR} = 1.0413$ ($\hat{\beta} = +0.0405, z = 39.87, p < 0.0001$)

---

## Summary of Empirical Results

| Model / Analytical Framework | Primary Empirical Finding | Analysis Reference |
| :--- | :--- | :--- |
| **Elementary Effect Inference** | Cohen's $d = 4.70$ (log), $d = 5.84$ (raw), $\eta^2 = 0.2971$, $r_{rb} = -0.9994$ | `generate_all_clean_figures.py` |
| **Optimal Booking Windows ($t^*$)** | Economy $t^* = 38.61$ days ($[38.42, 38.79]$), Business $t^* = 34.42$ days ($[33.08, 35.75]$) | `generate_all_clean_figures.py` |
| **Controlled Multiple Regression** | $R^2 = 92.23\%$, $R^2_{\text{CV}} = 92.19\% \pm 0.06\%$, $\text{RMSE}_{\log} = 0.3103$ | `generate_all_clean_figures.py` |
| **Model Comparison (GLRT)** | $\Lambda = 78,717.20$ ($df = 37, p < 0.0001$) on $\log(\text{price})$ | `generate_all_clean_figures.py` |
| **Restricted Interaction Model** | Vistara $\times$ Business: $\hat{\beta}_3 = +0.0809, \text{SE} = 0.0036, t = 22.65, p < 0.0001$ | `generate_all_clean_figures.py` |
| **Welch's ANOVA Variance Shares** | Carrier identity: 36.1% total log-fare variance ($76.93\%$ component variance, $F = 42,059.66$) | `generate_all_clean_figures.py` |
| **Sequential SPRT Simulation** | Production $\text{ASN} = 2.89$ ($\Delta\mu = 2.1834$); Calibration $\text{ASN} = 167.57$ ($\delta = 0.2$) | `generate_all_clean_figures.py` |
| **Supervised Classification** | Decision Tree: Accuracy $= 94.10\%$, Sens $= 91.16\%$, Spec $= 97.02\%$, Empirical $\text{AUC} = 0.9651$ | `generate_all_clean_figures.py` |
| **Economy Logistic Surge Risk** | FSC $\text{OR} = 3.2091$, Lead time $\text{OR} = 0.8693$, Direct $\text{OR} = 0.0975$ | `generate_all_clean_figures.py` |

---

## Repository Structure

```
├── Clean_Dataset.csv                  # Dataset containing 300,153 flight records
├── flight_analysis_stats.ipynb        # Master Jupyter Notebook (complete reproducible pipeline)
├── generate_all_clean_figures.py      # Master script to generate high-resolution figures (Figs 1-6)
├── requirements.txt                   # Python dependencies
├── README.md                          # Project documentation and reproduction guide
└── paper/
    ├── paper_english.tex              # Final submission manuscript in English LaTeX
    ├── paper_english.pdf              # Compiled paper PDF (single-column format)
    └── figures/                       # Generated high-resolution figures (fig1 to fig6)
```

---

## How to Reproduce

### 1. Prerequisites
Ensure Python 3.9+ and a LaTeX distribution (e.g., MiKTeX or TeX Live for compiling the PDF manuscript) are installed on your system.

### 2. Environment Setup
Clone the repository and install required dependencies:

```bash
git clone https://github.com/OriBraverman/flight-pricing-stats.git
cd flight-pricing-stats
pip install -r requirements.txt
```

### 3. Running Analysis & Generating Figures
To execute the figure generation script and reproduce all 6 figures:

```bash
python generate_all_clean_figures.py
```

### 4. Compiling the LaTeX Paper
To compile the single-column manuscript PDF:

```bash
cd paper
pdflatex -interaction=nonstopmode paper_english.tex
```

---

## License

This project is open-source under the [MIT License](LICENSE).

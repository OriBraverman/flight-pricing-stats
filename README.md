# Empirical Analysis of Airline Dynamic Pricing: Statistical Inference & Sequential Decision Engine

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the complete statistical analysis, dataset, Jupyter notebook, figure generation scripts, and LaTeX manuscript for an empirical investigation of domestic Indian flight pricing dynamics.

**GitHub Repository:** [https://github.com/OriBraverman/flight-pricing-stats.git](https://github.com/OriBraverman/flight-pricing-stats.git)

---

## Overview

Airfare dynamic pricing algorithms introduce significant price volatility over time, turning ticket purchasing timing into a complex decision under uncertainty. Analyzing an empirical dataset of **$N = 300,153$ domestic Indian flight observations** across 50 departure lead days, this project establishes a statistical framework to model fare trajectories, quantify carrier strategy variance, deploy real-time sequential recommendation engines, and evaluate counterfactual dynamic surge effects.

The project integrates parametric, non-parametric, sequential, and machine learning methods:
- **Large-Sample Effect-Size Inference:** Complementing standard hypothesis testing with monetary confidence intervals and standardized effect sizes to address sample overpowering.
- **Polynomial Price Curve Optimization:** Estimating quadratic cost-minimizing booking horizons for Economy and Business cabins.
- **Variance Component Decomposition & Interaction Modeling:** Disentangling airline brand pricing power from route-level variation and structural cabin interactions.
- **Sequential Decision Systems:** Developing single-stream and multi-modal Sequential Probability Ratio Tests (SPRT) for real-time optimal purchase triggers.
- **Counterfactual Dynamic Modeling & Surge Risk:** Quantifying last-minute fare surges using AR(2) counterfactual projections with placebo diagnostics and dynamic logistic surge classification.

---

## Key Findings

### 1. Booking Horizon Optimization & Regression Modeling
- **Optimal Booking Windows:** Differentiating fitted quadratic price curves identifies cost-minimizing lead times of **38.61 days** for Economy class and **34.42 days** for Business class.
- **Controlled Multiple Regression:** Confounder-neutralized regression achieves $R^2 = 92.23\%$ ($R^2_{\text{CV}} = 92.19\% \pm 0.06\%$, $\text{RMSE}_{\log} = 0.3103$).
- **Generalized Likelihood Ratio Test (GLRT):** Nested model comparison confirms the necessity of full control variables ($\Lambda = 78,717.20, \text{df} = 37, p < 0.0001$).
- **Cabin Interaction Dynamics:** Evaluating the structural non-zero carrier subset (Air India & Vistara, $N = 208,751$) yields a statistically significant interaction ($\hat{\beta}_3 = +0.0809, \text{SE} = 0.0036, t = 22.65, p < 0.0001$).

### 2. Effect Sizes & Variance Components
- **Standardized Effect Sizes:** Large-sample cabin comparisons demonstrate substantial effect magnitudes: Cohen's $d = 4.70$ (log scale), Cohen's $d = 5.84$ (raw scale), $\eta^2 = 0.2971$, and Rank-Biserial correlation $r_{rb} = -0.999$.
- **Variance Component Shares:** Carrier identity variance accounts for **36.1% of total** log-fare variance, representing **76.93%** of decomposed component variance ($\text{ICC}_{\text{airline}} = 76.93\%$, $\sigma^2_{\text{airline}} = 0.4470$), whereas route origin-destination categories account for $\text{ICC}_{\text{route}} = 1.84\%$ ($\sigma^2_{\text{route}} = 0.0107$).

### 3. Sequential Decision Engine & Classification
- **Single-Stream SPRT:** Under production settings ($\Delta\mu = 0.89$), Abraham Wald's SPRT achieves an Average Sample Number of $\text{ASN} = 2.89$ observations ($97.1\%$ reduction versus fixed-sample testing) with $98.1\%$ accuracy ($\text{ASN} = 167.57$ under tight calibration $\delta = 0.2$).
- **Multi-Modal SPRT:** Incorporating a synthetic Poisson demand/search proxy ($S_i$) reduces required observations to $\text{ASN} = 1.12$ under $H_1$ and $\text{ASN} = 1.10$ under $H_0$, reaching $99.6\%$ decision accuracy.
- **Decision Tree Classifier:** Supervised classification on held-out test data achieves **94.10% accuracy**, **91.16% Sensitivity**, **97.02% Specificity**, and an **AUC of 0.9775**.

### 4. Counterfactual Dynamics & Dynamic Surge Risk
- **AR(2) Counterfactual Net Surge:** Counterfactual estimation for last-minute bookings ($t \le 7$ days) isolates a net fare escalation of **+INR 1,484.19 (+14.10%)**.
- **Placebo Diagnostic:** A placebo intervention test at $t = 25$ days is statistically significant ($t = 7.61, p < 0.0001$), indicating pre-period trend drift and requiring the counterfactual estimate to be interpreted as an empirical upper bound.
- **Dynamic Logistic Surge Risk Model:** Modeling upper-quartile Economy dynamic fare surge risk ($Y=1$ if price $> \text{INR } 7,746$) yields:
  - Full-Service Carriers (FSC): $\text{OR} = 4.3067$ ($\hat{\beta} = +1.4602, p < 0.0001$)
  - Departure Lead Days (`days_left`): $\text{OR} = 0.8689$ ($13.1\%$ odds reduction per additional lead day, $p < 0.0001$)
  - Non-Stop Direct Flights (`direct`): $\text{OR} = 0.0733$ ($\hat{\beta} = -2.6125, p < 0.0001$)
  - Business Cabin Class: Quasi-complete separation ($\text{OR} = 180,348.06$)

---

## Summary of Empirical Results

| Model / Analytical Framework | Primary Empirical Finding | Analysis Reference |
| :--- | :--- | :--- |
| **Elementary Effect Inference** | Cohen's $d = 4.70$ (log), $d = 5.84$ (raw), $\eta^2 = 0.2971$, $r_{rb} = -0.999$ | Analysis Notebook |
| **Controlled Multiple Regression** | $R^2 = 92.23\%$, $R^2_{\text{CV}} = 92.19\% \pm 0.06\%$, $\text{RMSE}_{\log} = 0.3103$ | Analysis Notebook |
| **Model Comparison (GLRT)** | $\Lambda = 78,717.20$ ($\text{df} = 37, p < 0.0001$) | Analysis Notebook |
| **Restricted Interaction Model** | Vistara $\times$ Business: $\hat{\beta}_3 = +0.0809, \text{SE} = 0.0036, t = 22.65, p < 0.0001$ | Analysis Notebook |
| **Variance Component Shares** | Carrier identity: $36.1\%$ total log-fare variance ($76.93\%$ component variance) | Analysis Notebook |
| **Sequential Single-Stream SPRT** | Production $\text{ASN} = 2.89$ ($\Delta\mu = 0.89$, $98.1\%$ acc); Calibration $\text{ASN} = 167.57$ ($\delta = 0.2$) | Analysis Notebook |
| **Multi-Modal SPRT** | $\text{ASN} = 1.12$ ($H_1$), $1.10$ ($H_0$), $99.6\%$ accuracy | Analysis Notebook |
| **Supervised Classification** | Decision Tree: Accuracy $= 94.10\%$, Sens $= 91.16\%$, Spec $= 97.02\%$, $\text{AUC} = 0.9775$ | Analysis Notebook |
| **AR(2) Counterfactual Model** | Net Surge $= +\text{INR } 1,484.19$ ($+14.10\%$) | Analysis Notebook |
| **Placebo Diagnostic** | Placebo test at $t = 25$ lead days: $t = 7.61, p < 0.0001$ (upper bound context) | Analysis Notebook |
| **Dynamic Logistic Surge Risk** | FSC $\text{OR} = 4.3067$, Lead time $\text{OR} = 0.8689$, Direct $\text{OR} = 0.0733$, Business separation ($\text{OR} = 180,348.06$) | Analysis Notebook |

---

## Repository Structure

```
├── Clean_Dataset.csv                  # Dataset containing 300,153 flight records
├── flight_analysis_stats.ipynb        # Master Jupyter Notebook (complete reproducible pipeline)
├── generate_all_clean_figures.py      # Script to generate high-resolution figures
├── update_notebook.py                 # Notebook synchronization & execution script
├── requirements.txt                   # Python dependencies
├── README.md                          # Project documentation and reproduction guide
└── paper/
    ├── paper_english.tex              # Final submission manuscript in English LaTeX
    ├── paper_english.pdf              # Compiled paper PDF
    └── figures/                       # Generated high-resolution figures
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
To execute the complete analysis pipeline and regenerate figures:

```bash
# Run figure generation script
python generate_all_clean_figures.py

# Launch interactive Jupyter Notebook
jupyter notebook flight_analysis_stats.ipynb
```

### 4. Compiling the LaTeX Paper
To compile the manuscript PDF:

```bash
cd paper
pdflatex -interaction=nonstopmode paper_english.tex
```

---

## License

This project is open-source under the [MIT License](LICENSE).

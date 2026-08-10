# Empirical Analysis of Airline Dynamic Pricing: Statistical Inference & Sequential Decision Engine

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the complete statistical analysis, dataset, Jupyter notebook, clean figure generation script, and LaTeX manuscript for the final project in **Statistical Theory**.

**GitHub Repository URL:** [https://github.com/OriBraverman/flight-pricing-stats.git](https://github.com/OriBraverman/flight-pricing-stats.git)

---

## 📌 Project Overview
Airfare dynamic pricing algorithms create substantial price volatility, making optimal ticket purchase timing a critical consumer decision under uncertainty. Analyzing a dataset of **$N = 300,153$ domestic Indian flight observations** across 50 departure lead days, this project presents a comprehensive statistical investigation into price trajectories, carrier strategy interactions, real-time sequential recommendation engines, and counterfactual dynamics.

### Key Analytical Pillars & Innovations:
1. **Large Sample Effect-Size Inference (Pillar I):** Addressing sample overpowering ($N = 300,153$) by evaluating monetary confidence intervals and standardized effect sizes (Cohen's $d = 4.70$, $\eta^2 = 0.2971$, Rank-Biserial $r_{rb} = -0.999$) alongside White's HC3 robust standard errors.
2. **Polynomial Optimization & Variance Components (Pillar II):** Differentiating quadratic polynomial models to identify cost-minimizing booking windows at **36.65 lead days** for Economy ($34.00$ lead days for Business). Controlled multiple regression yields $R^2 = 92.23\%$ ($R^2_{\text{CV}} = 92.19\%$, $\text{RMSE}_{\log} = 0.3103$), with Generalized Likelihood Ratio Testing confirming control variable necessity ($\Lambda_{\text{GLRT}} = 162,208.22, p < 0.0001$).
3. **Restricted Estimable Interaction Model:** Handling structural zeros (0 Business class records in low-cost airlines) by evaluating the Air India & Vistara subset ($N = 208,751$), confirming a significant interaction ($\hat{\beta}_3 = +0.0809, p < 0.0001$).
4. **Descriptive Variance Component Decomposition:** Partitioning log-fare component variance across carrier brand identity ($\text{ICC}_{\text{airline}} = 76.93\%$, $\sigma^2_{\text{airline}} = 0.4470$) and route origin-destination categories ($\text{ICC}_{\text{route}} = 1.84\%$, $\sigma^2_{\text{route}} = 0.0107$, residual $\sigma^2_{\text{residual}} = 0.1234$).
5. **Real-Time Sequential SPRT Engine (Pillar III):** Implementing Abraham Wald's Sequential Probability Ratio Test (SPRT) achieving $ASN_{H1} = 2.89$ observations under alternative fare streams ($97.1\%$ sample reduction vs fixed testing). Multi-modal SPRT integrates a synthetic Poisson search proxy ($S_i$), achieving $ASN = 1.12$ under $H_1$ and $1.10$ under $H_0$.
6. **Decision Tree Classification:** Held-out test evaluation achieves $94.10\%$ accuracy, Sensitivity $= 91.16\%$, Specificity $= 97.02\%$, and $\text{AUC} = 0.9775$.
7. **Counterfactual Dynamics & Placebo Diagnostics (Pillar IV):** Estimating last-minute fare escalation using an AR(2) counterfactual model ($+\text{INR } 1,484.19$ or $+14.10\%$, baseline $\text{INR } 10,525.37$, observed $\text{INR } 12,009.56$). A placebo test at $t = 25$ lead days ($+0.0710$ log units, $t = 7.61, p < 0.0001$) explicitly highlights pre-period trend drift.
8. **Binary Logistic Dynamic Surge Risk Model:** Evaluating dynamic surge risk ($Y=1$ if price $> 75\text{th}$ percentile Economy threshold, i.e., INR 7,746), showing that full-service carrier status carries $\text{OR} = 4.3067$ ($\hat{\beta} = +1.4602, p < 0.0001$), each additional lead day reduces surge odds by $13.1\%$ ($\text{OR} = 0.8689, p < 0.0001$), direct non-stop flights carry $\text{OR} = 0.0733$ ($\hat{\beta} = -2.6125, p < 0.0001$), and Business class exhibits quasi-complete separation ($\text{OR} = 180,348.06$).

---

## 📂 Repository Structure

```
├── Clean_Dataset.csv                  # Dataset containing 300,153 flight records
├── flight_analysis_stats.ipynb        # Master Jupyter Notebook (complete reproducible pipeline)
├── generate_all_clean_figures.py      # Script to generate all 6 high-resolution figures
├── update_notebook.py                 # Notebook synchronization & execution script
├── requirements.txt                   # Python dependencies
├── README.md                          # Project documentation and reproduction guide
└── paper/
    ├── paper_english.tex              # Final submission paper in English LaTeX
    ├── paper_english.pdf              # Compiled paper PDF (6 pages)
    └── figures/                       # Generated figures (fig1 through fig6)
```

---

## 🛠️ Reproduction Instructions

### 1. Prerequisites
Ensure Python 3.9+ and a LaTeX environment (e.g. MiKTeX / TeX Live for building PDF) are installed.

### 2. Installation
Clone the repository and install required packages:

```bash
git clone https://github.com/OriBraverman/flight-pricing-stats.git
cd flight-pricing-stats
pip install -r requirements.txt
```

### 3. Running the Analysis and Generating Figures
To run the complete analysis notebook and regenerate all figures:

```bash
# Run figure generation script
python generate_all_clean_figures.py

# Launch Jupyter Notebook
jupyter notebook flight_analysis_stats.ipynb
```

### 4. Compiling the LaTeX Paper
To re-compile the paper PDF:

```bash
cd paper
pdflatex -interaction=nonstopmode paper_english.tex
```

---

## 📊 Summary of Main Statistical Results

| Model / Test Component | Methodological Framework | Primary Empirical Finding | Notebook Location |
| :--- | :--- | :--- | :--- |
| **Elementary Tests** | Welch ANOVA & Mann-Whitney U | Cohen's $d = 4.70$, $\eta^2 = 0.2971$, $r_{rb} = -0.999$ | Cell 5--9 |
| **Controlled Regression** | Confounder Neutralization | $R^2 = 92.23\%$, $R^2_{\text{CV}} = 92.19\%$, $\text{RMSE}_{\log} = 0.3103$ | Cell 26, 58 |
| **Model Comparison** | GLRT ($\chi^2_{\Delta df}$) | $\Lambda_{\text{GLRT}} = 162,208.22, p < 0.0001$ | Cell 58 |
| **Restricted Interaction** | Structural Zero Subset (Air India & Vistara) | $\hat{\beta}_3 = +0.0809, \text{SE} = 0.0036, t = 22.65, p < 0.0001$ | Cell 13--14 |
| **Variance Decomposition** | Descriptive ANOVA & ICC | $\text{ICC}_{\text{airline}} = 76.93\%$, $\text{ICC}_{\text{route}} = 1.84\%$ | Cell 48 |
| **Sequential SPRT** | Wald's Real-Time Decision Rule | $ASN_{H1} = 2.89$ observations ($97.1\%$ sample reduction) | Cell 40 |
| **Multimodal SPRT** | Synthetic Poisson Demand Proxy ($S_i$) | $ASN = 1.12$ ($H_1$), $1.10$ ($H_0$) ($99.6\%$ accuracy) | Cell 54 |
| **Decision Tree Classifier** | Held-Out Test Evaluation | Accuracy $= 94.10\%$, Sens $= 91.16\%$, Spec $= 97.02\%$, $\text{AUC} = 0.9775$ | Cell 42, 59 |
| **Counterfactual Modeling** | AR(2) Autoregressive Baseline ($t \le 7$) | Net Surge $\Delta_{\text{Causal}} = +\text{INR } 1,484.19$ ($+14.10\%$) | Cell 50 |
| **Placebo Diagnostic** | Time-Series Drift Test ($t = 25$) | $+0.0710$ log units, $t = 7.61, p < 0.0001$ (trend drift warning) | Cell 50 |
| **Binary Logistic Risk** | Surge Risk OR & Thresholds | Full Service $\text{OR} = 4.3067$, Days Left $\text{OR} = 0.8689$, Direct $\text{OR} = 0.0733$ | Cell 56 |

---

## 📄 License
This project is open-source under the [MIT License](LICENSE).

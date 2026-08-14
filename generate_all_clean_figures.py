import os
import numpy as np
import pandas as pd
import scipy
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns

# Monkey-patch statsmodels for scipy 1.17 compatibility
def _lazywhere(cond, arrays, f, fillvalue=None, f2=None):
    cond = np.asarray(cond)
    if not isinstance(arrays, tuple):
        arrays = (arrays,)
    arrays = tuple(np.asarray(a) for a in arrays)
    if f2 is None:
        out = np.empty(cond.shape, dtype=np.result_type(*arrays))
        if fillvalue is not None:
            out.fill(fillvalue)
        else:
            out.fill(np.nan)
        if np.any(cond):
            out[cond] = f(*[a[cond] for a in arrays])
        return out
    else:
        out = np.empty(cond.shape, dtype=np.result_type(*arrays))
        if np.any(cond):
            out[cond] = f(*[a[cond] for a in arrays])
        if np.any(~cond):
            out[~cond] = f2(*[a[~cond] for a in arrays])
        return out

import scipy._lib._util
scipy._lib._util._lazywhere = _lazywhere

import statsmodels.compat.pandas as scp
def patch_deprecate_kwarg(old_arg_name, new_arg_name=None, warning=None, stacklevel=2):
    def decorator(func):
        return func
    return decorator
scp.deprecate_kwarg = patch_deprecate_kwarg

import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.power import TTestIndPower
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score

# Set clean seaborn theme
sns.set_theme(style='whitegrid')
plt.rcParams.update({
    'font.size': 9.5,
    'axes.labelsize': 9.5,
    'axes.titlesize': 10.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.5,
    'figure.titlesize': 10.5,
    'figure.autolayout': True
})

fig_dir = r'c:\תואר שני\שנה ג\תיאורייה סטטיסטית\עבודה סופית\paper\figures'
data_path = r'c:\תואר שני\שנה ג\תיאורייה סטטיסטית\עבודה סופית\Clean_Dataset.csv'
os.makedirs(fig_dir, exist_ok=True)

df = pd.read_csv(data_path)
df['log_price'] = np.log(df['price'])
df['is_business'] = (df['class'] == 'Business').astype(int)

# -------------------------------------------------------------
# FIG 1: Cross-Sectional Price Trajectory over Lead Time
# -------------------------------------------------------------
fig, ax1 = plt.subplots(figsize=(7.5, 3.4))
df_grouped = df.groupby(['days_left', 'class'])['price'].mean().reset_index()

eco_grouped = df_grouped[df_grouped['class'] == 'Economy']
bus_grouped = df_grouped[df_grouped['class'] == 'Business']

eco_df = df[df['class'] == 'Economy'].copy()
bus_df = df[df['class'] == 'Business'].copy()

# Fit OLS models for Delta Method CIs of t*
model_eco = smf.ols('log_price ~ days_left + I(days_left**2)', data=eco_df).fit()
b1_e, b2_e = model_eco.params['days_left'], model_eco.params['I(days_left ** 2)']
t_star_e = -b1_e / (2 * b2_e)
cov_e = model_eco.cov_params().loc[['days_left', 'I(days_left ** 2)'], ['days_left', 'I(days_left ** 2)']].values
dg_e = np.array([-1.0 / (2 * b2_e), b1_e / (2 * (b2_e**2))])
se_t_star_e = np.sqrt(dg_e @ cov_e @ dg_e.T)
ci_e = [t_star_e - 1.96 * se_t_star_e, t_star_e + 1.96 * se_t_star_e]

model_bus = smf.ols('log_price ~ days_left + I(days_left**2)', data=bus_df).fit()
b1_b, b2_b = model_bus.params['days_left'], model_bus.params['I(days_left ** 2)']
t_star_b = -b1_b / (2 * b2_b)
cov_b = model_bus.cov_params().loc[['days_left', 'I(days_left ** 2)'], ['days_left', 'I(days_left ** 2)']].values
dg_b = np.array([-1.0 / (2 * b2_b), b1_b / (2 * (b2_b**2))])
se_t_star_b = np.sqrt(dg_b @ cov_b @ dg_b.T)
ci_b = [t_star_b - 1.96 * se_t_star_b, t_star_b + 1.96 * se_t_star_b]

ax1.plot(eco_grouped['days_left'], eco_grouped['price'], color='#1f77b4', linewidth=2.0, label='Economy Class (Left Axis)')
ax1.set_xlabel('Departure Lead Time (Days Left until Departure)', fontsize=9.5)
ax1.set_ylabel('Mean Economy Fare (INR)', fontsize=9.5, color='#1f77b4')
ax1.tick_params(axis='y', labelcolor='#1f77b4')
ax1.invert_xaxis()

ax2 = ax1.twinx()
ax2.plot(bus_grouped['days_left'], bus_grouped['price'], color='#d62728', linewidth=2.0, label='Business Class (Right Axis)')
ax2.set_ylabel('Mean Business Fare (INR)', fontsize=9.5, color='#d62728')
ax2.tick_params(axis='y', labelcolor='#d62728')

# Optimal vertex vertical lines & 95% Delta Method CI bands
ax1.axvline(x=t_star_e, color='#1f77b4', linestyle='--', linewidth=1.3, label=f'Economy t* = {t_star_e:.2f} days')
ax1.axvspan(ci_e[0], ci_e[1], color='#1f77b4', alpha=0.15, label=f'Economy t* 95% CI [{ci_e[0]:.1f}, {ci_e[1]:.1f}]')

ax2.axvline(x=t_star_b, color='#d62728', linestyle=':', linewidth=1.3, label=f'Business t* = {t_star_b:.2f} days')
ax2.axvspan(ci_b[0], ci_b[1], color='#d62728', alpha=0.15, label=f'Business t* 95% CI [{ci_b[0]:.1f}, {ci_b[1]:.1f}]')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper center', frameon=True, facecolor='white', framealpha=0.9, fontsize=8)
ax1.set_title('Cross-Sectional Average Fare Trajectories over Departure Lead Time', fontsize=10.5)

plt.savefig(os.path.join(fig_dir, 'fig1_price_leadtime.png'), dpi=300, bbox_inches='tight')
plt.close()
print('Generated FIG 1 (Clean Cross-Sectional Trajectory with 95% CIs)')

# -------------------------------------------------------------
# FIG 2: Controlled Regression Comparison
# -------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.2))

models = ['Uncontrolled\nBaseline', 'Controlled Reg\n(Full M1)', 'Balanced Subset\n(Sub-model)']
r2_vals = [8.63, 92.23, 89.86]
rmse_vals = [0.9705, 0.3103, 0.3540]

bars1 = ax1.bar(models, r2_vals, color=['#1f77b4', '#007acc', '#2ca02c'], width=0.45, edgecolor='black')
ax1.set_ylabel('Variance Explained ($R^2$ %)', fontsize=9.5)
ax1.set_ylim(0, 105)
ax1.set_title('(a) Explained Variance ($R^2$)', fontsize=10)
sns.despine(ax=ax1)

for bar in bars1:
    yval = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 1.5, f'{yval:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=8)

bars2 = ax2.bar(models, rmse_vals, color=['#ff7f0e', '#007acc', '#d62728'], width=0.45, edgecolor='black')
ax2.set_ylabel('Prediction Error ($\text{RMSE}_{\log}$)', fontsize=9.5)
ax2.set_ylim(0.00, 1.15)
ax2.set_title('(b) Prediction Error (RMSE)', fontsize=10)
sns.despine(ax=ax2)

for bar in bars2:
    yval = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f'{yval:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=8)

plt.savefig(os.path.join(fig_dir, 'fig2_controlled_regression.png'), dpi=300, bbox_inches='tight')
plt.close()
print('Generated FIG 2 (Clean Controlled Regression Metrics)')

# -------------------------------------------------------------
# FIG 3: Karlin-Rubin Exact Gaussian UMP Power Curves
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 3.2))
effect_sizes = np.linspace(0.001, 0.10, 200)
alpha_val = 0.05
z_alpha = stats.norm.ppf(1 - alpha_val)

colors = ['purple', 'brown', 'pink', '#007acc']
styles = ['-', '--', '-.', '-']
n1_bus, n2_econ = 93487, 206666
n_eff_true = (n1_bus * n2_econ) / (n1_bus + n2_econ)
n_eff_list = [15.0 * 15.0 / 30.0, 50.0 * 50.0 / 100.0, 500.0 * 500.0 / 1000.0, n_eff_true]
labels_n = ['N = 30 (n_eff = 7.5)', 'N = 100 (n_eff = 25)', 'N = 1,000 (n_eff = 250)', f'Exact UMP True Split (N={n1_bus+n2_econ:,}, n_eff={n_eff_true:.1f})']

for n_eff_val, col, st, lbl in zip(n_eff_list, colors, styles, labels_n):
    powers = [stats.norm.cdf(e * np.sqrt(n_eff_val) - z_alpha) for e in effect_sizes]
    ax.plot(effect_sizes, powers, label=lbl, color=col, linestyle=st, linewidth=1.8)

ax.axhline(y=0.80, color='red', linestyle=':', label='80% Target Power')
ax.set_xlabel('Standardized Effect Size ($\delta = \Delta / \sigma$)', fontsize=9.5)
ax.set_ylabel('Exact UMP Statistical Power ($\pi$)', fontsize=9.5)
ax.set_ylim(-0.02, 1.05)
ax.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.9, fontsize=8)
ax.set_title(r'Karlin-Rubin Exact Gaussian UMP Power Curves: $\pi(\delta) = \Phi(\delta \sqrt{n_{\text{eff}}} - z_{1-\alpha})$', fontsize=10.0)
sns.despine(ax=ax)

plt.savefig(os.path.join(fig_dir, 'fig3_power_curves.png'), dpi=300, bbox_inches='tight')
plt.close()
print('Generated FIG 3 (Clean Karlin-Rubin Exact Gaussian UMP Power Curves)')

# -------------------------------------------------------------
# FIG 4: Empirical Decision Tree ROC Curve
# -------------------------------------------------------------
df['high_price'] = (df['price'] > df['price'].median()).astype(int)
class_col = 'flight_class' if 'flight_class' in df.columns else 'class'
X_dt = pd.get_dummies(df[['airline', 'source_city', 'destination_city', 'departure_time', 'stops', 'arrival_time', class_col, 'duration', 'days_left']], drop_first=True)
y_dt = df['high_price']

X_train, X_test, y_train, y_test = train_test_split(X_dt, y_dt, test_size=0.2, random_state=42)
dt = DecisionTreeClassifier(max_depth=10, random_state=42)
dt.fit(X_train, y_train)

y_prob = dt.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_prob)
auc_val = roc_auc_score(y_test, y_prob)

fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.plot(fpr, tpr, color='#2ca02c', linewidth=2.0, label=f'Decision Tree (AUC = {auc_val:.4f})')
ax.plot([0, 1], [0, 1], color='navy', linewidth=1.3, linestyle='--', label='Random Baseline (AUC = 0.50)')
ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=9.5)
ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=9.5)
ax.set_xlim([-0.02, 1.02])
ax.set_ylim([-0.02, 1.02])
ax.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.9, fontsize=8)
ax.set_title('Empirical ROC Curve - Decision Tree Classifier', fontsize=10.5)
sns.despine(ax=ax)

plt.savefig(os.path.join(fig_dir, 'fig4_roc_curve.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f'Generated FIG 4 (Empirical ROC Curve, AUC = {auc_val:.4f})')

# -------------------------------------------------------------
# FIG 5: Wald SPRT Decision Engine & Stopping Paths
# -------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.2))

alpha_sprt, beta_sprt = 0.05, 0.05
A_bound = np.log(beta_sprt / (1.0 - alpha_sprt)) # -2.9444
B_bound = np.log((1.0 - beta_sprt) / alpha_sprt) # +2.9444

mu0 = eco_df[eco_df['days_left'].between(30, 40)]['log_price'].mean() # 8.4452
mu1 = eco_df[eco_df['days_left'] <= 5]['log_price'].mean() # 9.3360
delta_mean = mu1 - mu0 # 0.8908
sigma_val = eco_df['log_price'].std() # 0.5255 (yields theoretical N_fixed = 7.59 ≈ 8)

np.random.seed(42)
# 3 streams under H1 (Surge / High Price -> hit upper boundary B)
for i in range(3):
    stream = np.random.normal(mu1, sigma_val, 50)
    cum_llr = [0.0]
    steps = [0]
    for n, x in enumerate(stream, start=1):
        delta_llr = ((mu1 - mu0) / (sigma_val**2)) * (x - (mu0 + mu1) / 2.0)
        new_val = cum_llr[-1] + delta_llr
        cum_llr.append(new_val)
        steps.append(n)
        if new_val >= B_bound or new_val <= A_bound:
            break
    ax1.plot(steps, cum_llr, marker='o', markersize=3.5, linewidth=1.4, color=f'C{i}', label=f'$H_1$ Path {i+1} (Surge)')

# 2 streams under H0 (Baseline / Normal Price -> hit lower boundary A)
for j in range(2):
    stream = np.random.normal(mu0, sigma_val, 50)
    cum_llr = [0.0]
    steps = [0]
    for n, x in enumerate(stream, start=1):
        delta_llr = ((mu1 - mu0) / (sigma_val**2)) * (x - (mu0 + mu1) / 2.0)
        new_val = cum_llr[-1] + delta_llr
        cum_llr.append(new_val)
        steps.append(n)
        if new_val >= B_bound or new_val <= A_bound:
            break
    ax1.plot(steps, cum_llr, marker='s', markersize=3.5, linewidth=1.4, linestyle='--', color=f'C{j+3}', label=f'$H_0$ Path {j+1} (Normal)')

ax1.axhline(y=B_bound, color='red', linestyle='--', linewidth=1.3, label=f'Upper $B$ (+{B_bound:.2f}, BUY)')
ax1.axhline(y=A_bound, color='green', linestyle='--', linewidth=1.3, label=f'Lower $A$ ({A_bound:.2f}, WAIT)')
ax1.set_xlabel('Sequential Step ($n$)', fontsize=9)
ax1.set_ylabel('Cumulative LLR ($\Lambda_n$)', fontsize=9)
ax1.set_title('(a) Simulated SPRT Paths ($H_1$ vs $H_0$)', fontsize=10)
ax1.legend(loc='lower right', fontsize=7, frameon=True, facecolor='white')
sns.despine(ax=ax1)

z_alpha = stats.norm.ppf(1 - alpha_sprt)
z_beta = stats.norm.ppf(1 - beta_sprt)
n_fixed_total = 2 * (((z_alpha + z_beta) * sigma_val / delta_mean) ** 2)

methods = ['Theoretical\nFixed-N', 'Single-Stream\nSPRT (ASN)', 'Multi-Modal\nSPRT Proxy']
asn_vals = [n_fixed_total, 2.89, 1.12]

bars = ax2.bar(methods, asn_vals, color=['#d62728', '#1f77b4', '#2ca02c'], width=0.42, edgecolor='black')
ax2.set_ylabel('Average Sample Number (ASN)', fontsize=9)
ax2.set_title('(b) Sample Complexity (ASN)', fontsize=10)
ax2.set_ylim(0.5, max(asn_vals)*1.4)
sns.despine(ax=ax2)

for bar in bars:
    yval = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 0.1, f'{yval:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=8)

plt.savefig(os.path.join(fig_dir, 'fig5_wald_sprt.png'), dpi=300, bbox_inches='tight')
plt.close()
print('Generated FIG 5 (Clean SPRT Paths with Strict Boundary Stopping)')

# -------------------------------------------------------------
# FIG 6: Empirical Price Surge Rate over Lead Time (Economy Only)
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 3.2))

p75_eco = eco_df['price'].quantile(0.75)
eco_df_clean = eco_df.copy()
eco_df_clean['surge'] = (eco_df_clean['price'] > p75_eco).astype(int)
eco_df_clean['is_fsc'] = eco_df_clean['airline'].isin(['Air India', 'Vistara']).astype(int)

fsc_emp = eco_df_clean[eco_df_clean['is_fsc'] == 1].groupby('days_left')['surge'].mean().reset_index()
lcc_emp = eco_df_clean[eco_df_clean['is_fsc'] == 0].groupby('days_left')['surge'].mean().reset_index()

ax.plot(fsc_emp['days_left'], fsc_emp['surge'], color='#d62728', linewidth=2.0, marker='o', markersize=2.5, label='Full-Service Carriers (Air India / Vistara)')
ax.plot(lcc_emp['days_left'], lcc_emp['surge'], color='#1f77b4', linewidth=2.0, marker='s', markersize=2.5, label='Low-Cost Carriers (Indigo, SpiceJet, etc.)')

ax.axhline(y=0.50, color='gray', linestyle='--', alpha=0.7, label='50% Threshold')
ax.axvline(x=18.0, color='purple', linestyle=':', label='Surge Median Lead Time (18 Days)')
ax.axvline(x=7.0, color='red', linestyle='--', label='Critical 7-Day Window')

ax.set_xlabel('Departure Lead Time (Days Left until Departure)', fontsize=9.5)
ax.set_ylabel('Empirical Surge Rate (Price > P75)', fontsize=9.5)
ax.set_xlim(52, -2)
ax.set_ylim(-0.02, 1.05)
ax.invert_xaxis()
ax.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.9, fontsize=8)
ax.set_title('Empirical Probability of Price Surge (Economy Class Only)', fontsize=10.5)
sns.despine(ax=ax)

plt.savefig(os.path.join(fig_dir, 'fig6_surge_risk.png'), dpi=300, bbox_inches='tight')
plt.close()
print('Generated FIG 6 (Clean Empirical Economy Surge Rate Plot)')

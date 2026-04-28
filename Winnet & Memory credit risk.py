
=============================================================================
CREDIT RISK MODELING FRAMEWORK
Probability of Default (PD), Loss Given Default (LGD), Exposure at Default (EAD)
=============================================================================



# 0. IMPORTS

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
import shap

np.random.seed(42)


# 1. DATASET GENERATION

print("=" * 70)
print("SECTION 1: DATASET DEFINITION AND GENERATION")
print("=" * 70)

N = 10_000   # total loan portfolio

#  Borrower demographics & financials 
age               = np.random.randint(22, 70, N)
annual_income     = np.random.lognormal(mean=10.8, sigma=0.5, size=N).round(2)
years_employed    = np.clip(np.random.exponential(scale=5, size=N), 0, 40).round(1)
num_dependents    = np.random.choice([0, 1, 2, 3, 4], p=[0.35, 0.30, 0.20, 0.10, 0.05], size=N)

#  Loan features 
loan_purpose      = np.random.choice(
    ["Personal", "Mortgage", "Auto", "Business", "Education"],
    p=[0.30, 0.25, 0.20, 0.15, 0.10], size=N
)
loan_amount       = np.random.lognormal(mean=9.5, sigma=0.8, size=N).round(2)
interest_rate     = np.clip(np.random.normal(10, 3, N), 3, 25).round(2)
loan_term_months  = np.random.choice([12, 24, 36, 48, 60], p=[0.10, 0.20, 0.35, 0.20, 0.15], size=N)

#  Credit history 
credit_score      = np.clip(np.random.normal(650, 80, N), 300, 850).astype(int)
num_credit_lines  = np.random.poisson(lam=4, size=N)
credit_util_ratio = np.clip(np.random.beta(2, 5, N), 0, 1).round(4)
num_late_payments = np.random.choice([0, 1, 2, 3, 4, 5], p=[0.55, 0.20, 0.12, 0.07, 0.04, 0.02], size=N)
months_since_last_delinq = np.where(
    num_late_payments > 0,
    np.random.randint(1, 60, N),
    np.nan
)
bankruptcy_flag   = np.random.choice([0, 1], p=[0.95, 0.05], size=N)

#  Derived ratios 
debt_to_income    = np.clip((loan_amount * interest_rate / 1200) / (annual_income / 12), 0.01, 0.99).round(4)
loan_to_income    = np.clip(loan_amount / annual_income, 0.01, 10).round(4)

#  DEFAULT label (PD target) 
# Logistic model for realistic default probabilities
log_odds = (
    -4.0
    + 0.015 * (700 - credit_score) / 100
    + 1.5  * debt_to_income
    + 0.8  * credit_util_ratio
    + 0.4  * num_late_payments
    + 1.0  * bankruptcy_flag
    - 0.3  * np.log(annual_income / 50000 + 1)
    + 0.5  * (interest_rate > 15).astype(int)
    + np.random.normal(0, 0.5, N)
)
default_prob = 1 / (1 + np.exp(-log_odds))
default_flag = (np.random.uniform(0, 1, N) < default_prob).astype(int)

#  RECOVERY RATE (LGD target) - only meaningful for defaults 
recovery_base = (
    0.4
    + 0.15 * (loan_purpose == "Mortgage").astype(int)
    + 0.10 * (loan_purpose == "Auto").astype(int)
    - 0.10 * (loan_purpose == "Personal").astype(int)
    - 0.15 * bankruptcy_flag
    + 0.10 * (credit_score > 650).astype(int)
    + np.random.normal(0, 0.15, N)
)
recovery_rate = np.clip(recovery_base, 0.01, 0.99).round(4)
lgd           = (1 - recovery_rate).round(4)

#  EAD: Exposure at Default 
credit_limit         = loan_amount * np.random.uniform(0.8, 1.5, N)
current_balance      = loan_amount * np.random.uniform(0.3, 1.0, N)
unused_credit        = np.clip(credit_limit - current_balance, 0, None)
credit_conversion_factor = np.clip(
    0.5 + 0.3 * credit_util_ratio + np.random.normal(0, 0.1, N), 0.1, 1.0
)
ead = (current_balance + credit_conversion_factor * unused_credit).round(2)

#  Assemble DataFrame 
df = pd.DataFrame({
    # Demographics
    "age": age,
    "annual_income": annual_income,
    "years_employed": years_employed,
    "num_dependents": num_dependents,
    # Loan features
    "loan_purpose": loan_purpose,
    "loan_amount": loan_amount,
    "interest_rate": interest_rate,
    "loan_term_months": loan_term_months,
    # Credit history
    "credit_score": credit_score,
    "num_credit_lines": num_credit_lines,
    "credit_util_ratio": credit_util_ratio,
    "num_late_payments": num_late_payments,
    "months_since_last_delinq": months_since_last_delinq,
    "bankruptcy_flag": bankruptcy_flag,
    # Derived
    "debt_to_income": debt_to_income,
    "loan_to_income": loan_to_income,
    # Financial exposure
    "credit_limit": credit_limit.round(2),
    "current_balance": current_balance.round(2),
    "unused_credit": unused_credit.round(2),
    "credit_conversion_factor": credit_conversion_factor.round(4),
    # TARGETS
    "default_flag": default_flag,
    "recovery_rate": recovery_rate,
    "lgd": lgd,
    "ead": ead,
})

# Introduce ~3% realistic missing values
for col in ["months_since_last_delinq", "years_employed", "annual_income", "num_credit_lines"]:
    mask = np.random.choice([True, False], size=N, p=[0.03, 0.97])
    df.loc[mask, col] = np.nan

df.to_csv("/home/claude/credit_risk/data/loan_portfolio.csv", index=False)
print(f"\nDataset shape  : {df.shape}")
print(f"Default rate   : {df.default_flag.mean():.2%}")
print(f"Mean LGD       : {df.lgd.mean():.4f}")
print(f"Mean EAD       : ${df.ead.mean():,.2f}")
print("\nDataset saved → data/loan_portfolio.csv")


# 2. DATA PREPROCESSING

print("\n" + "=" * 70)
print("SECTION 2: DATA PREPROCESSING")
print("=" * 70)

df_clean = df.copy()

#  Missing value treatment 
print("\nMissing values before imputation:")
print(df_clean.isnull().sum()[df_clean.isnull().sum() > 0])

df_clean["months_since_last_delinq"].fillna(df_clean["months_since_last_delinq"].median(), inplace=True)
df_clean["years_employed"].fillna(df_clean["years_employed"].median(), inplace=True)
df_clean["annual_income"].fillna(df_clean["annual_income"].median(), inplace=True)
df_clean["num_credit_lines"].fillna(df_clean["num_credit_lines"].mode()[0], inplace=True)

print("\nMissing values after initial imputation:", df_clean.isnull().sum().sum())

# months_since_last_delinq still has NaN for non-delinquent accounts — fill with 0
df_clean["months_since_last_delinq"].fillna(0, inplace=True)
print("Missing values after full imputation:", df_clean.isnull().sum().sum())

#  Outlier capping (Winsorization at 1%-99%) 
num_cols = ["annual_income", "loan_amount", "credit_limit", "current_balance", "ead"]
for col in num_cols:
    lo, hi = df_clean[col].quantile([0.01, 0.99])
    df_clean[col] = df_clean[col].clip(lo, hi)

# Encode categoricals 
le = LabelEncoder()
df_clean["loan_purpose_enc"] = le.fit_transform(df_clean["loan_purpose"])
purpose_dummies = pd.get_dummies(df_clean["loan_purpose"], prefix="purpose", drop_first=True)
df_clean = pd.concat([df_clean, purpose_dummies], axis=1)

print("\nLoan purpose encoding:")
print(dict(zip(le.classes_, le.transform(le.classes_))))


# 3. EXPLORATORY DATA ANALYSIS

print("\n" + "=" * 70)
print("SECTION 3: EXPLORATORY DATA ANALYSIS")
print("=" * 70)

fig = plt.figure(figsize=(20, 24))
fig.patch.set_facecolor("#0d1117")
gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.35)

PALETTE = {"default": "#ef4444", "non-default": "#22c55e"}
C1, C2, C3 = "#3b82f6", "#f59e0b", "#8b5cf6"

def style_ax(ax, title):
    ax.set_facecolor("#161b22")
    ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.spines[:].set_color("#30363d")
    ax.set_title(title, color="#e2e8f0", fontsize=10, fontweight="bold", pad=8)
    ax.xaxis.label.set_color("#94a3b8")
    ax.yaxis.label.set_color("#94a3b8")

# 3.1 Default rate
ax1 = fig.add_subplot(gs[0, 0])
counts = df_clean["default_flag"].value_counts()
bars = ax1.bar(["Non-Default", "Default"], counts.values, color=[PALETTE["non-default"], PALETTE["default"]], width=0.5)
for bar, val in zip(bars, counts.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50, f"{val:,}\n({val/N:.1%})",
             ha="center", va="bottom", color="#e2e8f0", fontsize=9)
style_ax(ax1, "Default Distribution")
ax1.set_ylabel("Count")

# 3.2 Credit score by default
ax2 = fig.add_subplot(gs[0, 1])
for flag, label, color in [(0, "Non-Default", PALETTE["non-default"]), (1, "Default", PALETTE["default"])]:
    ax2.hist(df_clean.loc[df_clean.default_flag == flag, "credit_score"],
             bins=40, alpha=0.7, label=label, color=color, density=True)
style_ax(ax2, "Credit Score Distribution by Default")
ax2.legend(fontsize=8, labelcolor="#e2e8f0", facecolor="#161b22")
ax2.set_xlabel("Credit Score")

# 3.3 Default rate by credit score bucket
ax3 = fig.add_subplot(gs[0, 2])
df_clean["cs_bucket"] = pd.cut(df_clean["credit_score"], bins=[300,500,580,650,720,850],
                                labels=["300-500","500-580","580-650","650-720","720-850"])
dr_by_bucket = df_clean.groupby("cs_bucket")["default_flag"].mean() * 100
bars3 = ax3.bar(dr_by_bucket.index, dr_by_bucket.values, color=C1)
for bar, val in zip(bars3, dr_by_bucket.values):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, f"{val:.1f}%",
             ha="center", color="#e2e8f0", fontsize=8)
style_ax(ax3, "Default Rate by Credit Score Band")
ax3.set_xlabel("Credit Score Band"); ax3.set_ylabel("Default Rate (%)")
ax3.tick_params(axis='x', rotation=20)

# 3.4 LGD distribution
ax4 = fig.add_subplot(gs[1, 0])
ax4.hist(df_clean["lgd"], bins=50, color=C2, alpha=0.85, edgecolor="#30363d")
ax4.axvline(df_clean["lgd"].mean(), color="#ef4444", linestyle="--", linewidth=1.5, label=f"Mean={df_clean['lgd'].mean():.2f}")
style_ax(ax4, "LGD Distribution (Full Portfolio)")
ax4.set_xlabel("LGD"); ax4.legend(fontsize=8, labelcolor="#e2e8f0", facecolor="#161b22")

# 3.5 LGD by loan purpose
ax5 = fig.add_subplot(gs[1, 1])
lgd_by_purpose = df_clean.groupby("loan_purpose")["lgd"].mean().sort_values()
colors5 = [C2, C1, C3, "#10b981", "#ef4444"]
bars5 = ax5.barh(lgd_by_purpose.index, lgd_by_purpose.values, color=colors5[:len(lgd_by_purpose)])
for bar, val in zip(bars5, lgd_by_purpose.values):
    ax5.text(val + 0.002, bar.get_y() + bar.get_height()/2, f"{val:.3f}",
             va="center", color="#e2e8f0", fontsize=8)
style_ax(ax5, "Mean LGD by Loan Purpose")
ax5.set_xlabel("Mean LGD")

# 3.6 EAD distribution
ax6 = fig.add_subplot(gs[1, 2])
ax6.hist(df_clean["ead"], bins=50, color=C3, alpha=0.85, edgecolor="#30363d")
ax6.axvline(df_clean["ead"].mean(), color="#ef4444", linestyle="--", linewidth=1.5,
            label=f"Mean=${df_clean['ead'].mean():,.0f}")
style_ax(ax6, "EAD Distribution")
ax6.set_xlabel("EAD ($)"); ax6.legend(fontsize=8, labelcolor="#e2e8f0", facecolor="#161b22")

# 3.7 DTI vs Default
ax7 = fig.add_subplot(gs[2, 0])
for flag, label, color in [(0, "Non-Default", PALETTE["non-default"]), (1, "Default", PALETTE["default"])]:
    ax7.hist(df_clean.loc[df_clean.default_flag == flag, "debt_to_income"],
             bins=40, alpha=0.6, label=label, color=color, density=True)
style_ax(ax7, "Debt-to-Income by Default Status")
ax7.set_xlabel("DTI Ratio"); ax7.legend(fontsize=8, labelcolor="#e2e8f0", facecolor="#161b22")

# 3.8 Correlation heatmap
ax8 = fig.add_subplot(gs[2, 1:])
corr_cols = ["credit_score","debt_to_income","credit_util_ratio","num_late_payments",
             "annual_income","loan_amount","default_flag","lgd","ead"]
corr = df_clean[corr_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, ax=ax8, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
            center=0, linewidths=0.5, annot_kws={"size": 7},
            cbar_kws={"shrink": 0.7})
style_ax(ax8, "Correlation Matrix – Key Risk Variables")
ax8.tick_params(axis='x', rotation=40)

# 3.9 Late payments vs default rate
ax9 = fig.add_subplot(gs[3, 0])
dr_late = df_clean.groupby("num_late_payments")["default_flag"].mean() * 100
ax9.plot(dr_late.index, dr_late.values, color=PALETTE["default"], marker="o", linewidth=2)
style_ax(ax9, "Default Rate vs Num Late Payments")
ax9.set_xlabel("Num Late Payments"); ax9.set_ylabel("Default Rate (%)")

# 3.10 EAD vs Current Balance scatter
ax10 = fig.add_subplot(gs[3, 1])
sample = df_clean.sample(1000)
ax10.scatter(sample["current_balance"], sample["ead"], alpha=0.3,
             c=sample["default_flag"], cmap="RdYlGn_r", s=10)
style_ax(ax10, "EAD vs Current Balance (colour=default)")
ax10.set_xlabel("Current Balance ($)"); ax10.set_ylabel("EAD ($)")

# 3.11 LGD vs recovery rate
ax11 = fig.add_subplot(gs[3, 2])
ax11.scatter(df_clean.sample(2000)["recovery_rate"], df_clean.sample(2000)["lgd"],
             alpha=0.3, color=C2, s=8)
style_ax(ax11, "Recovery Rate vs LGD")
ax11.set_xlabel("Recovery Rate"); ax11.set_ylabel("LGD")

fig.suptitle("Credit Risk EDA Dashboard", color="#f1f5f9", fontsize=16, fontweight="bold", y=1.0)
plt.savefig("/home/claude/credit_risk/outputs/01_eda_dashboard.png", dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print("\nEDA dashboard saved → outputs/01_eda_dashboard.png")

#
# 4. FEATURE ENGINEERING
#
print("\n" + "=" * 70)
print("SECTION 4: FEATURE ENGINEERING")
print("=" * 70)

df_fe = df_clean.copy()

# Financial stress features
df_fe["payment_burden"]          = df_fe["loan_amount"] * df_fe["interest_rate"] / (df_fe["annual_income"] + 1)
df_fe["credit_stress_score"]     = df_fe["credit_util_ratio"] * (df_fe["num_late_payments"] + 1)
df_fe["income_stability"]        = df_fe["years_employed"] / (df_fe["age"] - 21 + 1)  # working years ratio
df_fe["log_annual_income"]       = np.log1p(df_fe["annual_income"])
df_fe["log_loan_amount"]         = np.log1p(df_fe["loan_amount"])
df_fe["interest_score_interact"] = df_fe["interest_rate"] * (850 - df_fe["credit_score"]) / 100

# Delinquency features
df_fe["ever_delinquent"]         = (df_fe["num_late_payments"] > 0).astype(int)
df_fe["high_utilization"]        = (df_fe["credit_util_ratio"] > 0.7).astype(int)

# Loan structure features
df_fe["monthly_payment_est"]     = (df_fe["loan_amount"] * df_fe["interest_rate"] / 1200) / \
                                   (1 - (1 + df_fe["interest_rate"]/1200)**(-df_fe["loan_term_months"]))
df_fe["balance_to_limit"]        = df_fe["current_balance"] / (df_fe["credit_limit"] + 1)
df_fe["unused_credit_ratio"]     = df_fe["unused_credit"] / (df_fe["credit_limit"] + 1)

print("Feature engineering complete.")
print(f"Features created: payment_burden, credit_stress_score, income_stability,")
print(f"                  log_annual_income, log_loan_amount, interest_score_interact,")
print(f"                  ever_delinquent, high_utilization, monthly_payment_est,")
print(f"                  balance_to_limit, unused_credit_ratio")


# 5. MODEL DEVELOPMENT

print("\n" + "=" * 70)
print("SECTION 5: MODEL DEVELOPMENT")
print("=" * 70)

#  5A. PD Model 
# Fill any remaining NaNs across entire feature dataframe
df_fe = df_fe.fillna(df_fe.median(numeric_only=True))
print(f"NaN count in df_fe after full imputation: {df_fe.isnull().sum().sum()}")

PD_FEATURES = [
    "credit_score", "debt_to_income", "credit_util_ratio", "num_late_payments",
    "bankruptcy_flag", "log_annual_income", "loan_to_income", "interest_rate",
    "payment_burden", "credit_stress_score", "income_stability",
    "interest_score_interact", "ever_delinquent", "high_utilization",
    "purpose_Education", "purpose_Mortgage", "purpose_Personal",
]
PD_FEATURES = [f for f in PD_FEATURES if f in df_fe.columns]
PD_FEATURES = list(dict.fromkeys(PD_FEATURES))  # deduplicate

X_pd = df_fe[PD_FEATURES]
y_pd = df_fe["default_flag"]

X_train_pd, X_test_pd, y_train_pd, y_test_pd = train_test_split(
    X_pd, y_pd, test_size=0.2, stratify=y_pd, random_state=42
)

scaler_pd = StandardScaler()
X_train_pd_s = scaler_pd.fit_transform(X_train_pd)
X_test_pd_s  = scaler_pd.transform(X_test_pd)

# Logistic Regression (baseline)
lr_pd = LogisticRegression(max_iter=500, C=0.5, class_weight="balanced", random_state=42)
lr_pd.fit(X_train_pd_s, y_train_pd)

# Random Forest (challenger)
rf_pd = RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced",
                                random_state=42, n_jobs=-1)
rf_pd.fit(X_train_pd, y_train_pd)

print(f"\nPD Logistic Regression AUC: {roc_auc_score(y_test_pd, lr_pd.predict_proba(X_test_pd_s)[:,1]):.4f}")
print(f"PD Random Forest AUC      : {roc_auc_score(y_test_pd, rf_pd.predict_proba(X_test_pd)[:,1]):.4f}")

#  5B. LGD Model 
# Use full dataset (LGD is estimated for ALL accounts in Basel models)
LGD_FEATURES = [
    "loan_purpose_enc", "credit_score", "bankruptcy_flag", "loan_to_income",
    "debt_to_income", "log_loan_amount", "interest_rate", "loan_term_months",
    "num_late_payments", "credit_util_ratio", "log_annual_income",
]
LGD_FEATURES = [f for f in LGD_FEATURES if f in df_fe.columns]

X_lgd = df_fe[LGD_FEATURES]
y_lgd = df_fe["lgd"]

X_train_lgd, X_test_lgd, y_train_lgd, y_test_lgd = train_test_split(
    X_lgd, y_lgd, test_size=0.2, random_state=42
)

scaler_lgd = StandardScaler()
X_train_lgd_s = scaler_lgd.fit_transform(X_train_lgd)
X_test_lgd_s  = scaler_lgd.transform(X_test_lgd)

ridge_lgd = Ridge(alpha=1.0)
ridge_lgd.fit(X_train_lgd_s, y_train_lgd)

gb_lgd = GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                                    random_state=42)
gb_lgd.fit(X_train_lgd, y_train_lgd)

lgd_pred_ridge = np.clip(ridge_lgd.predict(X_test_lgd_s), 0, 1)
lgd_pred_gb    = np.clip(gb_lgd.predict(X_test_lgd), 0, 1)

print(f"\nLGD Ridge RMSE      : {np.sqrt(mean_squared_error(y_test_lgd, lgd_pred_ridge)):.4f}")
print(f"LGD GradBoost RMSE  : {np.sqrt(mean_squared_error(y_test_lgd, lgd_pred_gb)):.4f}")

#  5C. EAD Model 
EAD_FEATURES = [
    "loan_amount", "current_balance", "unused_credit", "credit_util_ratio",
    "credit_limit", "log_annual_income", "balance_to_limit", "unused_credit_ratio",
    "loan_term_months", "interest_rate", "credit_score",
]
EAD_FEATURES = [f for f in EAD_FEATURES if f in df_fe.columns]

X_ead = df_fe[EAD_FEATURES]
y_ead = df_fe["ead"]

X_train_ead, X_test_ead, y_train_ead, y_test_ead = train_test_split(
    X_ead, y_ead, test_size=0.2, random_state=42
)

scaler_ead = StandardScaler()
X_train_ead_s = scaler_ead.fit_transform(X_train_ead)
X_test_ead_s  = scaler_ead.transform(X_test_ead)

ridge_ead = Ridge(alpha=1.0)
ridge_ead.fit(X_train_ead_s, y_train_ead)

gb_ead = GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
gb_ead.fit(X_train_ead, y_train_ead)

ead_pred_ridge = np.clip(ridge_ead.predict(X_test_ead_s), 0, None)
ead_pred_gb    = np.clip(gb_ead.predict(X_test_ead), 0, None)

print(f"\nEAD Ridge RMSE      : ${np.sqrt(mean_squared_error(y_test_ead, ead_pred_ridge)):,.2f}")
print(f"EAD GradBoost RMSE  : ${np.sqrt(mean_squared_error(y_test_ead, ead_pred_gb)):,.2f}")


# 6. MODEL EVALUATION

print("\n" + "=" * 70)
print("SECTION 6: MODEL EVALUATION")
print("=" * 70)

fig2, axes = plt.subplots(2, 3, figsize=(18, 12))
fig2.patch.set_facecolor("#0d1117")

def sa(ax, title):
    ax.set_facecolor("#161b22")
    ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.spines[:].set_color("#30363d")
    ax.set_title(title, color="#e2e8f0", fontsize=11, fontweight="bold", pad=8)
    ax.xaxis.label.set_color("#94a3b8")
    ax.yaxis.label.set_color("#94a3b8")

#  ROC Curve 
ax = axes[0, 0]
for model, X_t, name, color in [
    (lr_pd, X_test_pd_s,  "Logistic Reg", "#3b82f6"),
    (rf_pd, X_test_pd,    "Random Forest", "#f59e0b"),
]:
    probs = model.predict_proba(X_t)[:, 1]
    fpr, tpr, _ = roc_curve(y_test_pd, probs)
    auc = roc_auc_score(y_test_pd, probs)
    ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUC={auc:.4f})")
ax.plot([0,1],[0,1],"--", color="#475569")
sa(ax, "ROC Curve – PD Models")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.legend(fontsize=9, labelcolor="#e2e8f0", facecolor="#161b22")

#  Confusion Matrix 
ax = axes[0, 1]
y_pred_lr = lr_pd.predict(X_test_pd_s)
cm = confusion_matrix(y_test_pd, y_pred_lr)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Pred 0","Pred 1"], yticklabels=["Act 0","Act 1"],
            annot_kws={"size": 12, "color": "white"})
sa(ax, "Confusion Matrix – Logistic Regression PD")

#  Calibration Plot 
ax = axes[0, 2]
for model, X_t, name, color in [
    (lr_pd, X_test_pd_s, "Logistic Reg", "#3b82f6"),
    (rf_pd, X_test_pd,   "Random Forest", "#f59e0b"),
]:
    probs = model.predict_proba(X_t)[:, 1]
    fraction_pos, mean_pred = calibration_curve(y_test_pd, probs, n_bins=10)
    ax.plot(mean_pred, fraction_pos, color=color, marker="o", markersize=5, label=name)
ax.plot([0,1],[0,1],"--", color="#475569", label="Perfect Cal.")
sa(ax, "Calibration Curve – PD Models")
ax.set_xlabel("Mean Predicted Prob"); ax.set_ylabel("Fraction Positive")
ax.legend(fontsize=9, labelcolor="#e2e8f0", facecolor="#161b22")

#  LGD Actual vs Predicted 
ax = axes[1, 0]
ax.scatter(y_test_lgd[:500], lgd_pred_gb[:500], alpha=0.4, color="#f59e0b", s=15)
ax.plot([0,1],[0,1],"--", color="#ef4444", linewidth=1.5)
sa(ax, "LGD: Actual vs Predicted (GradBoost)")
ax.set_xlabel("Actual LGD"); ax.set_ylabel("Predicted LGD")
rmse_lgd = np.sqrt(mean_squared_error(y_test_lgd, lgd_pred_gb))
ax.text(0.05, 0.90, f"RMSE={rmse_lgd:.4f}\nR²={r2_score(y_test_lgd, lgd_pred_gb):.4f}",
        transform=ax.transAxes, color="#e2e8f0", fontsize=9)

#  EAD Actual vs Predicted 
ax = axes[1, 1]
ax.scatter(y_test_ead[:500], ead_pred_gb[:500], alpha=0.4, color="#8b5cf6", s=15)
ax.plot([y_test_ead.min(), y_test_ead.max()],[y_test_ead.min(), y_test_ead.max()],
        "--", color="#ef4444", linewidth=1.5)
sa(ax, "EAD: Actual vs Predicted (GradBoost)")
ax.set_xlabel("Actual EAD ($)"); ax.set_ylabel("Predicted EAD ($)")
rmse_ead = np.sqrt(mean_squared_error(y_test_ead, ead_pred_gb))
ax.text(0.05, 0.90, f"RMSE=${rmse_ead:,.0f}\nR²={r2_score(y_test_ead, ead_pred_gb):.4f}",
        transform=ax.transAxes, color="#e2e8f0", fontsize=9)

#  Model Comparison Bar Chart 
ax = axes[1, 2]
metrics = {
    "PD LR AUC":   roc_auc_score(y_test_pd, lr_pd.predict_proba(X_test_pd_s)[:,1]),
    "PD RF AUC":   roc_auc_score(y_test_pd, rf_pd.predict_proba(X_test_pd)[:,1]),
    "LGD Ridge R²": r2_score(y_test_lgd, lgd_pred_ridge),
    "LGD GB R²":   r2_score(y_test_lgd, lgd_pred_gb),
    "EAD Ridge R²": r2_score(y_test_ead, ead_pred_ridge),
    "EAD GB R²":   r2_score(y_test_ead, ead_pred_gb),
}
colors_bar = [C1, C1, C2, C2, C3, C3]
bars_m = ax.bar(range(len(metrics)), list(metrics.values()), color=colors_bar, alpha=0.85)
ax.set_xticks(range(len(metrics)))
ax.set_xticklabels(list(metrics.keys()), rotation=30, ha="right", fontsize=8)
for bar, val in zip(bars_m, metrics.values()):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, f"{val:.3f}",
            ha="center", color="#e2e8f0", fontsize=8)
sa(ax, "Model Performance Summary")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.1)

fig2.suptitle("Credit Risk Model Evaluation", color="#f1f5f9", fontsize=15, fontweight="bold")
plt.savefig("/home/claude/credit_risk/outputs/02_model_evaluation.png", dpi=150, bbox_inches="tight",
            facecolor=fig2.get_facecolor())
plt.close()
print("\nModel evaluation chart saved → outputs/02_model_evaluation.png")

# Full classification report
print("\nPD Model – Classification Report (Logistic Regression):")
print(classification_report(y_test_pd, lr_pd.predict(X_test_pd_s), target_names=["Non-Default","Default"]))


# 7. MODEL INTERPRETATION (SHAP)

print("\n" + "=" * 70)
print("SECTION 7: MODEL INTERPRETATION")
print("=" * 70)

fig3, axes3 = plt.subplots(1, 3, figsize=(21, 7))
fig3.patch.set_facecolor("#0d1117")

# PD – Logistic Regression Coefficients
ax = axes3[0]
coef_df = pd.DataFrame({
    "feature": PD_FEATURES,
    "coef": lr_pd.coef_[0]
}).sort_values("coef", key=abs, ascending=False).head(12)
colors_coef = ["#ef4444" if c > 0 else "#22c55e" for c in coef_df["coef"]]
ax.barh(coef_df["feature"], coef_df["coef"], color=colors_coef, alpha=0.85)
ax.axvline(0, color="#475569", linewidth=1)
sa(ax, "PD – Logistic Regression Coefficients\n(Red=increases risk, Green=decreases risk)")
ax.set_xlabel("Coefficient Value")

# LGD – Feature Importance (GradBoost)
ax = axes3[1]
fi_lgd = pd.DataFrame({
    "feature": LGD_FEATURES,
    "importance": gb_lgd.feature_importances_
}).sort_values("importance", ascending=False).head(10)
ax.barh(fi_lgd["feature"], fi_lgd["importance"], color=C2, alpha=0.85)
sa(ax, "LGD – Feature Importance (Gradient Boosting)")
ax.set_xlabel("Importance")

# EAD – Feature Importance (GradBoost)
ax = axes3[2]
fi_ead = pd.DataFrame({
    "feature": EAD_FEATURES,
    "importance": gb_ead.feature_importances_
}).sort_values("importance", ascending=False).head(10)
ax.barh(fi_ead["feature"], fi_ead["importance"], color=C3, alpha=0.85)
sa(ax, "EAD – Feature Importance (Gradient Boosting)")
ax.set_xlabel("Importance")

for ax in axes3:
    ax.set_facecolor("#161b22")
    ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.spines[:].set_color("#30363d")

fig3.suptitle("Model Interpretation – Key Risk Drivers", color="#f1f5f9", fontsize=14, fontweight="bold")
plt.savefig("/home/claude/credit_risk/outputs/03_model_interpretation.png", dpi=150, bbox_inches="tight",
            facecolor=fig3.get_facecolor())
plt.close()
print("\nInterpretation chart saved → outputs/03_model_interpretation.png")

# Coefficient interpretation
print("\nTop PD Logistic Regression Drivers (business interpretation):")
for _, row in coef_df.iterrows():
    direction = "INCREASES" if row["coef"] > 0 else "DECREASES"
    print(f"  {row['feature']:35s} → {direction} default probability (coef={row['coef']:+.4f})")


# 8. EXPECTED LOSS ESTIMATION

print("\n" + "=" * 70)
print("SECTION 8: EXPECTED LOSS ESTIMATION")
print("=" * 70)

# Score entire portfolio
df_portfolio = df_fe.copy()

# PD predictions
df_portfolio["pd_pred"] = rf_pd.predict_proba(df_portfolio[PD_FEATURES])[:, 1]

# LGD predictions
df_portfolio["lgd_pred"] = np.clip(gb_lgd.predict(df_portfolio[LGD_FEATURES]), 0, 1)

# EAD predictions
df_portfolio["ead_pred"] = np.clip(gb_ead.predict(df_portfolio[EAD_FEATURES]), 0, None)

# Expected Loss = PD × LGD × EAD
df_portfolio["expected_loss"] = (
    df_portfolio["pd_pred"] * df_portfolio["lgd_pred"] * df_portfolio["ead_pred"]
)

total_ead = df_portfolio["ead_pred"].sum()
total_el  = df_portfolio["expected_loss"].sum()
el_rate   = total_el / total_ead

print(f"\nPortfolio Expected Loss Summary:")
print(f"  Total EAD              : ${total_ead:>15,.2f}")
print(f"  Total Expected Loss    : ${total_el:>15,.2f}")
print(f"  EL Rate (EL/EAD)       : {el_rate:.4%}")
print(f"  Mean PD                : {df_portfolio['pd_pred'].mean():.4%}")
print(f"  Mean LGD               : {df_portfolio['lgd_pred'].mean():.4f}")
print(f"  Mean EAD               : ${df_portfolio['ead_pred'].mean():>10,.2f}")

# EL by loan purpose
el_by_purpose = df_portfolio.groupby("loan_purpose").agg(
    Mean_PD=("pd_pred", "mean"),
    Mean_LGD=("lgd_pred", "mean"),
    Mean_EAD=("ead_pred", "mean"),
    Total_EL=("expected_loss", "sum"),
    Count=("pd_pred", "count"),
).round(4)
print("\nExpected Loss by Loan Purpose:")
print(el_by_purpose.to_string())

# EL chart
fig4, axes4 = plt.subplots(1, 3, figsize=(18, 6))
fig4.patch.set_facecolor("#0d1117")

ax = axes4[0]
ax.hist(df_portfolio["pd_pred"], bins=60, color=C1, alpha=0.85, edgecolor="#30363d")
sa(ax, "PD Score Distribution\n(Full Portfolio)")
ax.set_xlabel("Predicted PD")

ax = axes4[1]
ax.hist(df_portfolio["expected_loss"], bins=60, color=C2, alpha=0.85, edgecolor="#30363d")
sa(ax, f"Expected Loss Distribution\n(Total: ${total_el:,.0f})")
ax.set_xlabel("Expected Loss ($)")

ax = axes4[2]
el_purpose = df_portfolio.groupby("loan_purpose")["expected_loss"].sum().sort_values(ascending=False)
bars4 = ax.bar(el_purpose.index, el_purpose.values / 1e6, color=[C1, C2, C3, "#10b981", "#ef4444"])
for bar, val in zip(bars4, el_purpose.values / 1e6):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f"${val:.1f}M",
            ha="center", color="#e2e8f0", fontsize=9)
sa(ax, "Total Expected Loss by Loan Purpose")
ax.set_xlabel("Loan Purpose"); ax.set_ylabel("Expected Loss ($M)")
ax.tick_params(axis='x', rotation=20)

for ax in axes4:
    ax.set_facecolor("#161b22")
    ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.spines[:].set_color("#30363d")

fig4.suptitle("Expected Loss Analysis  (EL = PD × LGD × EAD)", color="#f1f5f9", fontsize=14, fontweight="bold")
plt.savefig("/home/claude/credit_risk/outputs/04_expected_loss.png", dpi=150, bbox_inches="tight",
            facecolor=fig4.get_facecolor())
plt.close()
print("\nExpected loss chart saved → outputs/04_expected_loss.png")


# 9. MODEL VALIDATION

print("\n" + "=" * 70)
print("SECTION 9: MODEL VALIDATION")
print("=" * 70)

# Cross-validation for PD models
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_lr = cross_val_score(
    LogisticRegression(max_iter=500, C=0.5, class_weight="balanced", random_state=42),
    X_train_pd_s, y_train_pd, cv=cv, scoring="roc_auc"
)
cv_rf = cross_val_score(
    RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1),
    X_train_pd, y_train_pd, cv=cv, scoring="roc_auc"
)

print(f"\n5-Fold CV AUC – Logistic Regression : {cv_lr.mean():.4f} ± {cv_lr.std():.4f}")
print(f"5-Fold CV AUC – Random Forest       : {cv_rf.mean():.4f} ± {cv_rf.std():.4f}")

# Train vs Test AUC (overfitting check)
train_auc_lr = roc_auc_score(y_train_pd, lr_pd.predict_proba(X_train_pd_s)[:,1])
test_auc_lr  = roc_auc_score(y_test_pd,  lr_pd.predict_proba(X_test_pd_s)[:,1])
train_auc_rf = roc_auc_score(y_train_pd, rf_pd.predict_proba(X_train_pd)[:,1])
test_auc_rf  = roc_auc_score(y_test_pd,  rf_pd.predict_proba(X_test_pd)[:,1])

print(f"\nOverfitting Check:")
print(f"  LR  Train AUC: {train_auc_lr:.4f}  |  Test AUC: {test_auc_lr:.4f}  |  Gap: {train_auc_lr - test_auc_lr:.4f}")
print(f"  RF  Train AUC: {train_auc_rf:.4f}  |  Test AUC: {test_auc_rf:.4f}  |  Gap: {train_auc_rf - test_auc_rf:.4f}")

# Population Stability Index (PSI)
def calculate_psi(expected, actual, buckets=10):
    def scale_range(x, mn, mx):
        return (x - mn) / (mx - mn)
    breakpoints = np.arange(0, buckets + 1) / buckets
    expected_percents = np.histogram(expected, bins=np.quantile(expected, breakpoints))[0] / len(expected)
    actual_percents   = np.histogram(actual,   bins=np.quantile(expected, breakpoints))[0] / len(actual)
    expected_percents = np.where(expected_percents == 0, 0.0001, expected_percents)
    actual_percents   = np.where(actual_percents   == 0, 0.0001, actual_percents)
    psi = np.sum((actual_percents - expected_percents) * np.log(actual_percents / expected_percents))
    return psi

pd_train_scores = lr_pd.predict_proba(X_train_pd_s)[:, 1]
pd_test_scores  = lr_pd.predict_proba(X_test_pd_s)[:, 1]
psi_value = calculate_psi(pd_train_scores, pd_test_scores)

print(f"\nPopulation Stability Index (PSI): {psi_value:.4f}")
print(f"  PSI < 0.10 → Stable  |  0.10–0.25 → Moderate shift  |  >0.25 → Unstable")
stability = "STABLE ✓" if psi_value < 0.10 else ("MODERATE SHIFT" if psi_value < 0.25 else "UNSTABLE ✗")
print(f"  Assessment: {stability}")

# Validation chart
fig5, axes5 = plt.subplots(1, 3, figsize=(18, 6))
fig5.patch.set_facecolor("#0d1117")

ax = axes5[0]
models_cv = ["LR CV Mean", "RF CV Mean"]
means = [cv_lr.mean(), cv_rf.mean()]
stds  = [cv_lr.std(), cv_rf.std()]
bars5 = ax.bar(models_cv, means, color=[C1, C2], alpha=0.85, yerr=stds, capsize=6, ecolor="#475569")
ax.axhline(0.5, color="#475569", linestyle="--", linewidth=1)
for bar, val in zip(bars5, means):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f"{val:.4f}",
            ha="center", color="#e2e8f0", fontsize=10)
sa(ax, "5-Fold CV AUC (PD Models)")
ax.set_ylim(0.5, 1.0); ax.set_ylabel("AUC")

ax = axes5[1]
metrics_ov = ["LR Train", "LR Test", "RF Train", "RF Test"]
values_ov  = [train_auc_lr, test_auc_lr, train_auc_rf, test_auc_rf]
colors_ov  = [C1, C1, C2, C2]
bars_ov = ax.bar(metrics_ov, values_ov, color=colors_ov, alpha=0.75)
for bar, val in zip(bars_ov, values_ov):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002, f"{val:.4f}",
            ha="center", color="#e2e8f0", fontsize=9)
sa(ax, "Train vs Test AUC\n(Overfitting Check)")
ax.set_ylim(0.5, 1.05); ax.set_ylabel("AUC")

ax = axes5[2]
ax.hist(pd_train_scores, bins=40, alpha=0.6, color=C1, density=True, label="Train")
ax.hist(pd_test_scores,  bins=40, alpha=0.6, color=C2, density=True, label="Test")
sa(ax, f"PD Score Distribution Stability\n(PSI = {psi_value:.4f} – {stability})")
ax.set_xlabel("Predicted PD"); ax.legend(fontsize=9, labelcolor="#e2e8f0", facecolor="#161b22")

for ax in axes5:
    ax.set_facecolor("#161b22")
    ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.spines[:].set_color("#30363d")

fig5.suptitle("Model Validation & Stability Analysis", color="#f1f5f9", fontsize=14, fontweight="bold")
plt.savefig("/home/claude/credit_risk/outputs/05_model_validation.png", dpi=150, bbox_inches="tight",
            facecolor=fig5.get_facecolor())
plt.close()
print("\nValidation chart saved → outputs/05_model_validation.png")


# FINAL SUMMARY

print("\n" + "=" * 70)
print("FINAL RESULTS SUMMARY")
print("=" * 70)
print(f"""
PD MODEL
  Logistic Regression AUC : {roc_auc_score(y_test_pd, lr_pd.predict_proba(X_test_pd_s)[:,1]):.4f}
  Random Forest AUC       : {roc_auc_score(y_test_pd, rf_pd.predict_proba(X_test_pd)[:,1]):.4f}
  5-Fold CV AUC (LR)      : {cv_lr.mean():.4f} ± {cv_lr.std():.4f}

LGD MODEL
  Ridge Regression RMSE   : {np.sqrt(mean_squared_error(y_test_lgd, lgd_pred_ridge)):.4f}
  Gradient Boosting RMSE  : {np.sqrt(mean_squared_error(y_test_lgd, lgd_pred_gb)):.4f}
  Gradient Boosting R²    : {r2_score(y_test_lgd, lgd_pred_gb):.4f}

EAD MODEL
  Ridge Regression RMSE   : ${np.sqrt(mean_squared_error(y_test_ead, ead_pred_ridge)):,.2f}
  Gradient Boosting RMSE  : ${np.sqrt(mean_squared_error(y_test_ead, ead_pred_gb)):,.2f}
  Gradient Boosting R²    : {r2_score(y_test_ead, ead_pred_gb):.4f}

EXPECTED LOSS
  Total Portfolio EAD     : ${total_ead:,.2f}
  Total Expected Loss     : ${total_el:,.2f}
  EL Rate                 : {el_rate:.4%}
""")

# Save portfolio results
df_portfolio[["loan_amount","credit_score","default_flag","pd_pred","lgd_pred","ead_pred","expected_loss"]]\
    .to_csv("/home/claude/credit_risk/outputs/portfolio_results.csv", index=False)
print("Portfolio results saved → outputs/portfolio_results.csv")
print("\n✅ All sections complete. All outputs saved to outputs/")

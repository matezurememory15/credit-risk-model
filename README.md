# Credit Risk Modeling Framework
### Probability of Default (PD) | Loss Given Default (LGD) | Exposure at Default (EAD)

---

## Project Overview

This project implements a **comprehensive credit risk modeling framework** aligned with Basel II/III IRB (Internal Ratings-Based) requirements. It estimates all three components of Expected Loss:

```
Expected Loss (EL) = PD × LGD × EAD
```

A simulated loan portfolio of **10,000 accounts** is generated with realistic distributions and inter-variable correlations.

---

## Project Structure

```
credit_risk/
├── credit_risk_model.py       # Full end-to-end modeling script
├── data/
│   └── loan_portfolio.csv     # Simulated dataset (10,000 loans)
├── outputs/
│   ├── 01_eda_dashboard.png         # Exploratory Data Analysis
│   ├── 02_model_evaluation.png      # ROC, Confusion Matrix, Calibration
│   ├── 03_model_interpretation.png  # Feature importance & coefficients
│   ├── 04_expected_loss.png         # EL distribution & breakdown
│   ├── 05_model_validation.png      # CV, overfitting check, PSI
│   └── portfolio_results.csv        # Per-loan PD/LGD/EAD/EL predictions
└── README.md
```

---

## Dataset Description

### Variables

| Variable | Type | Description |
|----------|------|-------------|
| `age` | Integer | Borrower age (22–70) |
| `annual_income` | Float | Annual gross income ($) |
| `years_employed` | Float | Years at current employer |
| `num_dependents` | Integer | Number of dependants |
| `loan_purpose` | Categorical | Personal / Mortgage / Auto / Business / Education |
| `loan_amount` | Float | Original loan principal ($) |
| `interest_rate` | Float | Annual interest rate (%) |
| `loan_term_months` | Integer | Loan duration in months |
| `credit_score` | Integer | Credit bureau score (300–850) |
| `num_credit_lines` | Integer | Total open credit lines |
| `credit_util_ratio` | Float | Credit utilisation (0–1) |
| `num_late_payments` | Integer | Historical late payments |
| `months_since_last_delinq` | Float | Months since last delinquency (NaN if none) |
| `bankruptcy_flag` | Binary | Ever declared bankruptcy |
| `debt_to_income` | Float | Monthly debt / monthly income |
| `loan_to_income` | Float | Loan amount / annual income |
| `credit_limit` | Float | Total credit limit ($) |
| `current_balance` | Float | Current outstanding balance ($) |
| `unused_credit` | Float | Credit limit minus balance ($) |
| `credit_conversion_factor` | Float | CCF for EAD estimation |

### Target Variables

| Target | Model | Description |
|--------|-------|-------------|
| `default_flag` | PD | 1 = defaulted within 12 months |
| `lgd` | LGD | Loss Given Default = 1 − Recovery Rate |
| `ead` | EAD | Estimated exposure at time of default ($) |

---

## Methodology

### 1. Data Preprocessing
- **Missing values**: Median imputation for numeric; mode for categorical
- **Outliers**: Winsorization at 1st–99th percentile
- **Encoding**: Label encoding + one-hot encoding for loan purpose

### 2. Feature Engineering
| Feature | Formula | Purpose |
|---------|---------|---------|
| `payment_burden` | loan_amount × rate / income | Affordability stress |
| `credit_stress_score` | util_ratio × (late_payments + 1) | Combined credit risk signal |
| `income_stability` | years_employed / working_years | Employment quality |
| `interest_score_interact` | interest_rate × (850 − credit_score) | Risk-price interaction |
| `balance_to_limit` | balance / credit_limit | Utilisation depth |
| `unused_credit_ratio` | unused / credit_limit | Available headroom |

### 3. Models

#### PD Model
| Model | AUC |
|-------|-----|
| Logistic Regression (baseline) | **0.6916** |
| Random Forest (challenger) | 0.5926 |

> **Selected**: Logistic Regression — better generalisation, lower overfitting gap (0.004 vs 0.36), interpretable coefficients.

#### LGD Model
| Model | RMSE | R² |
|-------|------|----|
| Ridge Regression (baseline) | 0.1711 | — |
| Gradient Boosting (challenger) | **0.1473** | **0.38** |

#### EAD Model
| Model | RMSE | R² |
|-------|------|----|
| Ridge Regression (baseline) | $1,414 | — |
| Gradient Boosting (challenger) | $1,427 | **0.99** |

> EAD is strongly predicted by balance and limit features (R² = 0.99).

### 4. Expected Loss
```
Total Portfolio EAD : $170,340,797
Total Expected Loss : $ 26,238,920
EL Rate             :       15.40%
```

---

## How to Run

```bash
# Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn shap xgboost

# Run the full pipeline
python credit_risk_model.py
```

---

## Key Risk Drivers (PD Model)

| Driver | Direction | Business Meaning |
|--------|-----------|-----------------|
| `num_late_payments` | ↑ Risk | Past delinquency is the strongest predictor |
| `debt_to_income` | ↑ Risk | High repayment burden relative to income |
| `bankruptcy_flag` | ↑ Risk | Prior insolvency history |
| `credit_util_ratio` | ↑ Risk | High utilisation signals financial stress |
| `credit_score` | ↓ Risk | Higher score = lower default probability |
| `log_annual_income` | ↓ Risk | Higher income buffers against default |

---

## Model Validation

| Metric | Result |
|--------|--------|
| 5-Fold CV AUC (LR) | 0.673 ± 0.034 |
| Train/Test AUC gap (LR) | 0.004 — no overfitting |
| Population Stability Index | 0.006 — **STABLE** |

---

## References
- Basel Committee on Banking Supervision (2006). *International Convergence of Capital Measurement and Capital Standards (Basel II)*.
- Siddiqi, N. (2006). *Credit Risk Scorecards*. Wiley.
- Anderson, R. (2007). *The Credit Scoring Toolkit*. Oxford University Press.

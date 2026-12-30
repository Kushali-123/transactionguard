# TransactionGuard

A fraud detection system for card payments, built to be explainable: every feature and modelling choice is backed by an experiment, and every decision is logged in [`DECISIONS.md`](DECISIONS.md).

**Headline result (v2):** on a later, held-out time period, the final pipeline (XGBoost, calibrated probabilities, cost-based approve / review / decline) cut the estimated cost of fraud plus customer friction by **69% compared with a single score threshold** ($59,754 vs $192,451), while missing fewer frauds (232 vs 341 of 2,145). Test PR-AUC **0.865** (v1: 0.813; random guessing: 0.004).

Every model choice in v2 was made on a validation period. The test period was opened three times, once per finished stage, and nothing was tuned on it.

---

## 1. Data

- **Dataset:** Sparkov simulated card transactions (Kaggle, "Credit Card Transactions Fraud Detection Dataset"). 1.85M transactions from about 1,000 cards, 2019 to 2020. Amounts are in USD.
- **Fraud is rare:** 0.58% of training transactions and 0.39% of test transactions. A model that says "never fraud" is 99.4% accurate and catches nothing, so accuracy is not used anywhere in this project.
- **Time-based splits, not random:**

| Split | Period | Used for |
|---|---|---|
| Fit | 1 Jan 2019 to 31 Mar 2020 | Training the model |
| Validation | 1 Apr 2020 to 21 Jun 2020 | Every choice: depth, threshold, calibration, cost policy, new features |
| Test | 21 Jun 2020 to 31 Dec 2020 | Reporting only |

- **Test measures new thefts:** 214 of the 218 cards with fraud in the test period (98%) had no fraud in training.

## 2. What the data showed (EDA)

| Finding | Evidence | What it led to |
|---|---|---|
| Fraud comes in **bursts** | Median stolen card: 10 fraud transactions within ~45 hours | Velocity features, and later the 24-hour burst feature |
| Fraud amounts are much **larger** | Median $397 for fraud vs $47 for honest payments | `log_amt`, and amount compared with the card's own history |
| Fraud is concentrated **at night** | 1.5% to 2.9% fraud rate from 22:00 to 03:00 | `hour` and `is_night` |
| Category matters | `shopping_net` 1.76% vs `shopping_pos` 0.72% | `category`, one-hot encoded |
| Cards have long histories | Median 1,054 transactions per card in train (min 7) | Per-card history features are meaningful |

The `merchant` column starts with `fraud_` on every row, honest or not, so it is not leakage.

## 3. Features

All features are built in **SQL (DuckDB window functions)** and only look **backwards** from the current transaction.

| Feature | Meaning |
|---|---|
| `past_1h`, `past_24h`, `past_7d` | Earlier transactions on the same card in that window |
| `velocity_ratio` | `past_24h / ((past_7d + 1) / 7)`: how much faster than its usual pace the card is used |
| `amt_ratio` | Amount ÷ the card's average of earlier transactions |
| `max_amt_ratio_24h` | **v2.** Largest `amt_ratio` on the card in the past 24 hours (found by error analysis, see section 6) |
| `n_past_txns` | How much history the card has |
| `log_amt` | Log of the amount |
| `hour`, `is_night` | Hour of day, and a 22:00 to 03:00 flag |
| `category`, `city_pop` | Merchant category (one-hot) and city population |

**Dropped on purpose:** IDs and personal details, and **gender, age and job**, for fairness. `cc_num` only groups each card's history and is never a model input. Home-to-shop distance showed no difference (median 78 km for both) and was left out.

**Leakage checks:** every window ends at the current row or earlier; the first-transaction fill uses the training average only; no feature uses earlier fraud labels. The burst feature was also recomputed by hand from past rows only for a sample row, and matched.

## 4. Models

Class imbalance is handled with **class weights** (`scale_pos_weight` ≈ 171) rather than undersampling.

| Model | Test PR-AUC |
|---|---|
| Random guess | 0.004 |
| Logistic regression + scaling + `is_night` | 0.229 |
| XGBoost v1 (depth 6, all training data) | 0.813 |
| **XGBoost v2 (depth 3, fit period, + `max_amt_ratio_24h`)** | **0.865** |

- **Depth chosen on validation:** depths 3 to 6 all scored about 0.855 on validation, while training scores rose with depth (0.890 to 0.968). Deeper trees were memorising, so depth 3 was chosen.
- Logistic regression plateaued around 0.2 because it cannot combine signals like "large amount **and** night **and** faster than usual"; trees can.

## 5. From scores to decisions

**Step 1: a threshold fixed on validation.** A threshold of 0.613, chosen on validation for a 1% false-positive rate, caught **84.1%** of fraud on test at a **0.69%** false-positive rate (model without the burst feature). v1 reported 91% at 1%, but that threshold had been picked using test labels; this replaces it.

**Step 2: calibration.** Class weights inflate scores (validation average score 3.1% vs a real fraud rate of 0.58%), so scores are not probabilities. Isotonic regression beat a weight-correction formula on a held-out slice of validation (Brier 0.00200 vs 0.00232) and was used to turn scores into real fraud chances.

**Step 3: cost-based actions.** Each payment gets the cheapest of three actions:

| Action | Expected cost (p = calibrated fraud chance, A = amount) |
|---|---|
| Approve | p × (A + $5 dispute fee) |
| Review (OTP, assumed to stop 90% of fraud) | $5 + 0.1 × p × (A + 5) |
| Decline | (1 − p) × $15 (lost fee and annoyed customer) |

The costs are assumptions. On validation, the cost policy beat the single threshold under all five assumption sets tried (18% to 51% cheaper).

**Results on test:**

| | Single threshold | Cost policy, v2 model without burst feature | **Cost policy, final v2 model** |
|---|---|---|---|
| Frauds missed (of 2,145) | 341 | 422 | **232** |
| Honest payments declined | 3,813 | 965 | **883** |
| Honest payments sent to OTP | 0 | 1,578 | 1,570 |
| **Total cost** | $192,451 | $112,222 | **$59,754** |

The cost policy deliberately lets some small frauds through: approving a $9 payment at 31% fraud risk is cheaper than a $5 OTP.

## 6. Error analysis

Reading the validation frauds the model missed (never the test set): they were small (median $21), smaller than the card's usual (`amt_ratio` 0.34), and mostly in everyday categories. But they usually sat next to a large suspicious payment on the same card. The new feature `max_amt_ratio_24h` captures this (median 15.7 for missed frauds vs 1.6 for honest payments).

| Check | Old model | With burst feature |
|---|---|---|
| Validation PR-AUC | 0.854 | **0.915** |
| Half of validation never studied | 0.885 | **0.937** |
| Training PR-AUC (overfitting check) | 0.890 | 0.936 (gap 0.02) |

## 7. Explaining decisions (SHAP)

Using XGBoost's built-in SHAP values (`pred_contribs=True`), every score splits into one push per feature, and the pushes add up exactly to the score.

| Feature | Mean absolute push |
|---|---|
| `log_amt` | 3.17 |
| `max_amt_ratio_24h` | 2.25 |
| `is_night` | 1.05 |
| `n_past_txns` | 0.65 |
| `amt_ratio` | 0.58 |

Example: a declined $314 night-time grocery payment (89% fraud chance) was pushed up mainly by amount (+3.7) and category (+2.4). Overlapping size features share credit, so they are read together rather than one at a time.

## 8. Limitations

- **Simulated data** with about 1,000 cardholders. Patterns are cleaner than real fraud, so the numbers are likely optimistic.
- **Drift:** validation PR-AUC 0.915 vs test 0.865, and the fraud rate fell from 0.58% to 0.39%. A threshold fixed in advance behaved more strictly on test than planned.
- **Cost figures are assumptions**, not measured business costs.
- **Per-customer friction:** wrong declines fell 4×, but over the 6-month test period most cardholders were still declined at least once.
- **Card fraud only.** Crypto fraud, account takeover and fraud rings are not covered.

## 9. In progress

- **Monitoring:** monthly drift checks (PSI) on key features and on the model score, with alert levels
- **Real-time scoring API** that reuses the same feature code as training

## How to run

1. Download `fraudTrain.csv` and `fraudTest.csv` from Kaggle into `data/raw/` (data is not committed to Git).
2. Create the environment: `python -m venv .venv`, activate it, then `pip install pandas duckdb scikit-learn xgboost matplotlib seaborn jupyter`.
3. Run the notebooks in order: `notebooks/01_eda.ipynb`, then `notebooks/02_model_v2.ipynb`. [Kittu: check these names match yours, then delete this note]

All design choices, with the alternatives considered and the evidence, are in [`DECISIONS.md`](Decisions.md).

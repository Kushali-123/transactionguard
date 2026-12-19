# TransactionGuard

A fraud detection model for card payments, built to be explainable: every feature and modelling choice is backed by an experiment, and every decision is logged in [`DECISIONS.md`](DECISIONS.md).

**Headline result:** on a later, unseen time period, the XGBoost model catches **91% of fraud while flagging only 1% of honest payments** (test PR-AUC **0.81**, against 0.004 for random guessing).

---

## 1. Data

- **Dataset:** Sparkov simulated card transactions (Kaggle, "Credit Card Transactions Fraud Detection Dataset"). 1.85M transactions from about 1,000 cards, 2019 to 2020. Amounts are in USD.
- **Fraud is rare:** 0.58% of training transactions and 0.39% of test transactions. A model that says "never fraud" is 99.4% accurate and catches nothing, so accuracy is not used anywhere in this project.
- **Time-based split, not random:** train is 1 Jan 2019 to 21 Jun 2020, test is 21 Jun 2020 to 31 Dec 2020, with no overlap. In production a model always predicts the future from the past; a random split would let it learn from the future.
- **Test measures new thefts:** 214 of the 218 cards with fraud in the test period (98%) had no fraud in training, so the score reflects detecting new thefts, not remembering past victims.

## 2. What the data showed (EDA)

| Finding | Evidence | What it led to |
|---|---|---|
| Fraud comes in **bursts** | Median stolen card: 10 fraud transactions within ~45 hours | Velocity features (transactions in the last 1h / 24h / 7d) |
| Fraud amounts are much **larger** | Median $397 for fraud vs $47 for honest payments; both skewed | `log_amt`, and amount compared with the card's own history |
| Fraud is concentrated **at night** | 1.5% to 2.9% fraud rate from 22:00 to 03:00, about 0.1% the rest of the day | `hour` and `is_night` |
| Online categories are riskier, mostly | `shopping_net` 1.76% vs `shopping_pos` 0.72%; but grocery is the other way round | `category`, one-hot encoded |
| Cards have long histories | Median 1,054 transactions per card in train (min 7) | Per-card history features are meaningful on this dataset |

The `merchant` column starts with `fraud_` on every row, honest or not. Checked: it carries no signal, so it is not leakage.

## 3. Features

All features are built in **SQL (DuckDB window functions)** over train and test stacked in time order, and every feature only looks **backwards** from the current transaction.

| Feature | Meaning |
|---|---|
| `past_1h`, `past_24h`, `past_7d` | Earlier transactions on the same card in that window |
| `velocity_ratio` | `past_24h / ((past_7d + 1) / 7)`: how much faster than its own usual pace the card is being used. +1 smoothing avoids dividing by zero |
| `amt_ratio` | Amount ÷ the card's average of **earlier** transactions |
| `n_past_txns` | How much history the card has (0 for its first transaction) |
| `log_amt` | Log of the amount, so a few huge payments don't dominate the linear model |
| `hour`, `is_night` | Hour of day, and a 22:00 to 03:00 flag |
| `category`, `city_pop` | Merchant category (one-hot) and city population |

**Two findings that shaped the features:**
- **Raw velocity counts barely separated fraud** (median `past_24h`: 4 for fraud vs 3 for honest), because normal speed differs a lot between cards. Normalising per card fixed it: median `velocity_ratio` is **1.56 for fraud vs 0.98 for honest**.
- **Amount compared with the card's usual** is the strongest single feature: median `amt_ratio` is **5.3× for fraud vs 0.66× for honest**.

**Dropped on purpose:** IDs and personal details (`cc_num`, `trans_num`, names, street, city, state, zip, `unix_time`), and **gender, age and job**, for fairness: a payment should not be declined partly because of who the customer is. `cc_num` is used only to group each card's history, never as a model input. Home-to-shop distance was built but showed no difference (median 78 km for both), likely because the simulator places shops randomly near home, so it was left out.

**Leakage check:** windows end at the current row (`- 1`) or at `1 PRECEDING`, so a transaction never sees itself or the future. The first-transaction fill value uses the training average only. No feature uses the fraud label of earlier transactions, which in real life arrives weeks later.

## 4. Models and results

Class imbalance is handled with **class weights** (missing a fraud costs ~171× an honest mistake) rather than undersampling, so the model still learns from every honest transaction.

| Model | Train PR-AUC | Test PR-AUC | Recall at 1% FPR (test) |
|---|---|---|---|
| Random guess | | 0.004 | |
| Logistic regression | | 0.170 | |
| + scaling | | 0.182 | |
| + scaling + `is_night` | | 0.229 | 69% |
| **XGBoost** | **0.960** | **0.813** | **91%** |

**What the comparison shows:**
- Logistic regression plateaued around 0.2. It is a straight-line model, so it cannot express combinations like "large amount **and** night **and** faster than usual". XGBoost can, and scores 0.81.
- `is_night` improved logistic regression by 26% but XGBoost by 0%. A tree can learn "hour ≥ 22 or hour ≤ 3" from raw `hour`; a linear model cannot.
- Scaling also let logistic regression finish training (it did not converge with unscaled features such as `city_pop`).

**Reading the 91%:** with about 553,000 honest test transactions, a 1% false-positive rate still means roughly 5,500 honest payments flagged, more than the number of frauds. Choosing the right threshold therefore depends on the cost of each kind of mistake, which is the next step.

## 5. Limitations

- **Simulated data.** Patterns such as the sharp 22:00 to 03:00 fraud window are cleaner than real fraud, so these numbers are likely optimistic.
- **Overfitting gap.** Train PR-AUC 0.96 vs test 0.81. Part may be memorisation, part may be change over time (the test period has a lower fraud rate). Not tuned yet.
- **`n_past_txns` grows with time,** so test values are larger than anything seen in training. Trees cannot extrapolate, which may contribute to the gap.
- **Card fraud only.** Crypto fraud, account takeover and fraud rings are not covered.

## 6. Next steps (in progress)

- Tune XGBoost (simpler trees, early stopping) on a **time-based validation set**, looking at the test set only once at the end
- Choose approve / review / decline thresholds from the **cost** of each mistake
- **Error analysis:** read the missed frauds and the wrongly flagged customers, and group them
- **Per-prediction explanations** with SHAP ("why was this payment flagged?")
- **Monitoring:** monthly drift checks on features and scores (PSI), with alerts
- A real-time scoring API that reuses the same feature code as training

## How to run

1. Download `fraudTrain.csv` and `fraudTest.csv` from Kaggle into `data/raw/` (data is not committed to Git).
2. Create the environment: `python -m venv .venv`, activate it, then `pip install pandas duckdb scikit-learn xgboost matplotlib seaborn jupyter`.
3. Run `notebooks/01_eda.ipynb` from top to bottom.

All design choices, with the alternatives considered and the evidence, are in [`DECISIONS.md`](DECISIONS.md).

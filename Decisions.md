# Decision log

Every important choice in TransactionGuard: what I decided, what else I considered, why, and the evidence.

## D1: Cards with little or no history
- **Decision:** A card's first transaction has no earlier average, so it gets a fallback value (the average amount across all cards, from train only). I also added `n_past_txns`, the number of earlier transactions on the card, which is 0 for the first one.
- **Considered:** leaving it empty (NULL), or filling in the average of all cards without a flag.
- **Why:** the flag tells the model the card is new, so it can learn whether "new card + large amount" is risky. Filling alone would hide that the value is a guess.
- **Evidence:** min 7, median 1,054 transactions per card in train. Not yet tested; an ablation with and without `n_past_txns` is planned.

## D2: DuckDB for the data and features
- **Decision:** load the CSVs into DuckDB and build features in SQL.
- **Considered:** pandas only.
- **Why:** the velocity features are SQL window functions ("transactions on this card in the last 24 hours"), which are clearer in SQL than in pandas. DuckDB handles 1.85M rows on a laptop in seconds, needs no server, and hands results straight to pandas. It also shows SQL skills.
- **Trade-off:** one more tool to learn. In production the features would come from a warehouse or Spark, but the SQL carries over.

## D3: Columns to drop, keep and use to build features
- **Drop:** `column00`, `first`, `last`, `street`, `city`, `state`, `zip`, `unix_time`, `trans_num`, `gender`, `dob`/age, `job`
- **Build features only:** `cc_num`, `merchant`, `trans_date_trans_time`, `lat`, `long`, `merch_lat`, `merch_long`
- **Keep as is:** `amt`, `category`, `city_pop`
- **Target:** `is_fraud`
- **Why:** IDs and row numbers carry no pattern. Names and street are personal details, and lat/long already give the location. `unix_time` is a copy of the timestamp. `cc_num` is used only to group each card's history; giving it to the model would let it memorise cards instead of learning patterns. Gender, age and job are dropped for fairness: declining a card partly because of who the customer is would be discrimination. Job also has about 500 values, and the card's own spending history already captures how much the person usually spends.
- **The `fraud_` prefix:** every merchant name starts with `fraud_`. I checked: it is on 100% of rows, honest and fraud, so it carries no signal and is not leakage. `merchant` is kept only for a later feature, "first time this card shops here" (not built yet).

## D4: Velocity normalised per card
- **Decision:** `velocity_ratio = past_24h ÷ ((past_7d + 1) / 7)`
- **Considered:** using the raw counts `past_1h`, `past_24h`, `past_7d` only.
- **Why:** raw velocity counts barely separated fraud (median `past_24h`: 4 for fraud vs 3 for honest), because normal speed varies a lot between cards. Comparing each card with its own usual pace fixes that. +1 smoothing avoids dividing by zero and calms small counts.
- **Evidence:** median `velocity_ratio` 1.56 for fraud vs 0.98 for honest.

## D5: Amount compared with the card's usual
- **Decision:** `amt_ratio = amount ÷ card's earlier average` (filled with the train-wide average for first payments, see D1).
- **Considered:** raw amount only.
- **Why:** the same amount is normal for one card and very unusual for another.
- **Evidence:** median `amt_ratio` 5.3× for fraud vs 0.66× for honest. Honest sits below 1 because amounts are skewed: a few big purchases pull each card's average up. Dividing by the card's past median could be tried later.

## D6: Home-to-shop distance left out
- **Decision:** `dist_km` was built but left out of v1.
- **Why:** no difference between fraud and honest (median 78 km for both), likely because the simulator places shops randomly near home. In real data distance is usually a strong signal, so I would revisit it there.

## D7: Class weights for the class imbalance
- **Decision:** class weights (`class_weight="balanced"` for logistic regression, `scale_pos_weight` ≈ 171 for XGBoost).
- **Considered:** doing nothing, and undersampling the honest transactions.
- **Why:** missing a fraud gets a much bigger penalty, and the model still learns from all 1.3M training rows. Undersampling throws away normal behaviour and risks more false positives. The test set is never changed.
- **Side effect:** scores are pushed upward, so they rank payments but are not true probabilities (calibration would fix this if needed).

## D8: Leakage check
| Feature | Why it's safe |
|---|---|
| `log_amt`, `hour`, `is_night`, `category`, `city_pop` | Known at the moment of payment, before anyone knows if it's fraud |
| `past_1h`, `past_24h`, `past_7d`, `velocity_ratio` | Only count earlier payments (the window ends at the current row, and `- 1` removes the row itself) |
| `n_past_txns`, `amt_ratio` | Window ends at `1 PRECEDING`, so the current payment is never in its own average |
| First-payment fill value | Average from train only, so no test data leaks in |
| (all of them) | No feature uses `is_fraud` of earlier payments, so no label is used anywhere. In real life labels arrive weeks later |

## D9: Time-based split
- **Decision:** train on 1 Jan 2019 to 21 Jun 2020, test on 21 Jun to 31 Dec 2020, as in the original files.
- **Considered:** a random split with `train_test_split`.
- **Why:** a random split shuffles future transactions into training, so the model would learn from the future. In production the model always predicts new payments from past data. Features are computed on train and test stacked in time order, so test transactions can use their card's earlier history, which would exist in real life.
- **Evidence:** 214 of 218 cards with fraud in test (98%) had no fraud in train, so the test measures new thefts.

## D10: Model choice
- **Decision:** XGBoost as the main model, logistic regression as the baseline.
- **Evidence (test PR-AUC):** logistic regression 0.170, with scaling 0.182, with scaling and `is_night` 0.229; XGBoost 0.813. Recall at 1% false-positive rate: 69% vs 91%.
- **Why:** logistic regression plateaued around 0.2. It is a straight-line model: each feature adds risk on its own, so it cannot express combinations such as "large amount **and** night **and** faster than usual". Trees can.
- **`is_night`:** +26% for logistic regression, 0% for XGBoost. A tree can learn "hour ≥ 22 or hour ≤ 3" from raw `hour`; a straight line cannot be high at both ends of the hours and low in the middle.
- **Scaling:** without it, logistic regression did not converge in 1,000 steps (features such as `city_pop` are in the millions).

## D11: Overfitting gap accepted for v1
- **Decision:** report train PR-AUC 0.960 vs test 0.813 honestly and tune later.
- **Considered:** simpler trees (`max_depth` 4 instead of 6), and early stopping.
- **Why:** 0.81 on a later, unseen period is already strong, and I wanted to apply as soon as possible. Part of the gap may be memorisation and part may be change over time (the test period has a lower fraud rate).
- **Next:** tune on a time-based validation set cut from the end of train, and look at the test set only once at the end. Tuning on test would be leakage.

## Things to check later
- Train rows have values like 1,430 for `n_past_txns`. It's not leakage, but it grows steadily with time, so test rows will all have bigger values than anything the model saw in training. Trees can't handle values outside what they've seen; they treat them all like the biggest training value. It might be quietly part of the train/test gap.

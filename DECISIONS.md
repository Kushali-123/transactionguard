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

## D12: max_depth = 3, chosen on a time-based validation set
Validation = 1 Apr to 21 Jun 2020, cut from the end of train; the model is fitted on 1 Jan 2019 to 31 Mar 2020 only.

max_depth	Fit PR-AUC	Val PR-AUC
3	0.890	0.854
4	0.915	0.856
5	0.945	0.854
6	0.968	0.859
Validation stays flat while fit rises, so extra depth was memorisation. Chose 3: same validation score, much smaller gap (0.04 vs 0.11). Validation (~0.85) vs v1 test (0.81) suggests the test drop is mostly drift, not overfitting.

## D13: Threshold fixed on validation, test opened once
Threshold 0.613 chosen on validation for a 1% false-positive rate (val recall 92.9%, FPR 1.0%). Kept the fit-only depth-3 model (no retrain). Test, opened once: recall 84.1%, FPR 0.69%. Both moved together, so the model scored the later period lower overall (drift). This replaces v1's "91% at 1% FPR", whose threshold was picked using test labels.

## D14: Cost assumptions for approve / review / decline
Missed fraud: amount + $5 (refund via chargeback plus a handling fee)
False decline: $15 flat (lost fee, risk of losing the customer)
Review (OTP): $5 per review; assume it stops 90% of fraud
Expected cost: Approve = p × (A + 5); Decline = (1 − p) × 15; Review = 5 + 0.1 × p × (A + 5). Pick the cheapest per payment. These are assumptions, not measured costs; D16 checks the conclusion holds when they change.

## D15: Calibrate scores with isotonic regression
Class-weighted scores averaged 3.1% on validation vs a real fraud rate of 0.58%, so they are not probabilities. Compared two fixes in a fair race: validation split at 16 May; the isotonic step learned on the first half; both graded on the second half; test not used.

Average	Brier
Raw scores	3.1%	0.0105
A: formula (undo the class weight)	0.37%	0.00232
B: isotonic regression	0.53%	0.00200
Real	0.58%	everyone at 0.58% ≈ 0.0058
Chose B: lower Brier, average closer to reality. The formula over-corrected, likely because other things besides the weight bend the scores. Final calibrator re-fitted on all of validation. On test, calibrated mean 0.36% vs real 0.39%.

## D16: Cost policy instead of a single threshold
On validation half b (16 May to 21 Jun, 98,606 payments, 576 frauds), model without the burst feature: missed frauds median $21 vs declined frauds median $747; total cost $29,536 vs $37,112 for the 0.613 threshold (20% cheaper).

Decline cost	Review cost	Threshold	Cost policy	Saving
$15	$5	$37,112	$29,536	20%
$30	$5	$51,377	$32,401	37%
$50	$5	$70,397	$34,734	51%
$15	$2	$37,112	$19,970	46%
$15	$10	$37,112	$30,251	18%
Test (one look, $15 / $5): $112,222 vs $192,451 (42% cheaper). The policy missed more frauds by count (422 vs 341) but lost fewer fraud dollars, and declined 965 honest payments vs 3,813 (plus 1,578 sent to OTP).

## D17: Burst feature max_amt_ratio_24h, found by error analysis
Error analysis on validation half b only. Missed frauds (89 of 576): median $21, amt_ratio 0.34, 61% in misc_pos, personal_care, kids_pets, health_fitness, mostly at night. Idea: thieves spend in bursts, so a small fraud sits next to a big one. max_amt_ratio_24h = MAX(amt_ratio) over the card's past 24 hours, including the current row. Medians: missed 15.7, caught 14.1, honest 1.6.

Checks (same depth-3 settings, only the feature changed):

Val PR-AUC 0.854 → 0.915
Half a only (never studied): 0.885 → 0.937
Fit 0.936 vs val 0.915: no overfitting
Recomputed by hand from past rows for one sample row: matched [update if the 1,000-row check is run]
Adopted. Recalibrated (Brier 0.0015 vs 0.0020) and redid the cost policy; validation half b bill $17,083 vs $29,536. Test (third look): $59,754 vs $112,222 (previous v2) vs $192,451 (single threshold); missed 232 of 2,145; honest declined 883; OTP 1,570. Test PR-AUC 0.865 (v1 0.813).

## D18: SHAP with XGBoost's built-in pred_contribs
Used predict(..., pred_contribs=True) instead of the shap library: same values, no install risk on Python 3.14. Values are in raw-score (log-odds) units and add up exactly to the raw score. Top features by mean absolute push: log_amt 3.17, max_amt_ratio_24h 2.25, is_night 1.05, n_past_txns 0.65, amt_ratio 0.58. velocity_ratio is not in the top 10; the burst feature likely captures the same signal. Overlapping size features share credit, so they are read together.

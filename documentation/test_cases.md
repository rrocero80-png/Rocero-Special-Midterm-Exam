# Test Cases (design)

Executed automatically with `python -m tests.run_test_cases`; actual results are written to `test_results.md`.
Manual UI check: repeat TC1 and TC2 in *Predict Demand* and record a screenshot.

| ID | Type | Input / scenario | Expected result |
|----|------|------------------|-----------------|
| TC1 | Valid input | Summer, July, 17:00, Wednesday, clear, 28 °C, 50 % humidity, 10 km/h wind | Every model returns a whole, non-negative count; a Low/Moderate/High level is assigned |
| TC2 | Boundary / unusual input | Winter, January, 00:00, Sunday holiday, heavy rain/snow, 0 °C, 100 % humidity, maximum wind (67 km/h) | No error, no NaN; displayed counts never negative |
| TC3 | Prediction / model output | Best model: 17:00 vs 03:00 under identical summer working-day clear conditions | Predicted demand at 17:00 is higher than at 03:00 |
| TC4 | Data rules | Feature list and chronological split | No casual / registered / instant / cnt among features; all training rows earlier than test rows; train share ≈ 80 % |
| TC5 | Boundary input | Predicted counts of (Low threshold − 1), Low threshold, (High threshold − 1), High threshold | Low, Moderate, Moderate, High |
| TC6 | Model output | Metrics for all models | RMSE² = MSE, RMSE ≥ MAE, R² ≤ 1 |

**Manual UI test sheet (fill in while demonstrating)**

| ID | Actual result observed in the app | Pass/Fail |
|----|-----------------------------------|-----------|
| TC1 | | |
| TC2 | | |
| TC3 | | |

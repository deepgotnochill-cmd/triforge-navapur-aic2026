# Discoveries & Forensic Evidence — Navapur Delivery Time

All findings below are verified directly on `train.csv` (`77,382` rows) and `test.csv` (`33,061` rows) using strictly leakage-free 5-fold validation.

## 1. Three-Partner System & UTC → IST Correction
- `DMY` (`dd-mm-yyyy HH:MM`): rider ratings quantized to `0.5` steps.
- `ISO` (`yyyy-mm-dd HH:MM:SS`): rider ratings quantized to `0.1` steps.
- `ISO_Z` (`yyyy-mm-ddTHH:MM:SSZ`): rider ratings quantized to `0.01` steps; timestamps are **UTC** and require **`+5:30` IST** conversion.
- **Measured impact:** Adding the `+5:30` IST fix improved `V19_CONSERVATIVE` from **`4.965041 → 4.9589`** (5/5 folds).

## 2. Greedy Sinusoidal Rider Profile Reconstruction (`rider_fit`)
- Label-free analysis shows rider ratings follow a 9-week cycle: `round_partner(min(c + 0.06 * sin(2πw/9 + φ), 5))`.
- Our greedy matcher in `notebooks/TRIFORGE_APEX_V25_PROVEN_T4.ipynb` recovers **192 distinct rider profiles** (`rid`, baseline `c`, phase `φ`) strictly from input features in ~0.7–0.9s.

## 3. River, 3-Bridge Geometry & Spline-Drift Fix
- Navapur is split by a curved river with 3 bridges (~`11.8%` crossings; mean **`59.30 min`** vs **`38.93 min`** non-crossing).
- Error-density mapping (`src/map_river_exact.py`) proved V19's cubic-spline river drifted **`2–4 km`** at both ends:
  - Mid-city (`16.43–16.625`): extreme error rate (`|log(y/oof)| > 0.28`) is flat at **`0.6%–1.0%`**.
  - South `[16.385, 16.400)`: **`8.97%`** (**~10×** baseline, `mean_res = +0.512`).
  - South `[16.400, 16.415)`: **`4.32%`** (**~5×** baseline).
  - North `[16.640, 16.655)`: **`5.37%`** (**~6×** baseline).
- Replacing the diverging ends with a clamped/smooth-sine river and verified `[6, 182]` clipping improved **5/5 folds** (`4.961112 → 4.955433`).

## 4. Uniform ~10% Multiplicative Noise Floor (Non-Top-8)
- Across `66,479` non-top-8 rows (`85.9%` of data, RMSE **`4.182`** clipped), all three partners share identical relative noise:
  - `DMY`: `rel_std = 0.1009` (`RMSE 4.126`)
  - `ISO`: `rel_std = 0.0989` (`RMSE 3.898`)
  - `ISO_Z`: `rel_std = 0.0968` (`RMSE 5.278` purely due to higher mean `51.80` vs `38.93`)
- No major unmodeled event dates remain (worst daily mean residual is `±0.34 min`).

## 5. Bimodal Travel-Time Slope Law (Top-8 Groups)
- Eight `(rider_vehicle, rider_age)` groups (`10,903` rows, `14.1%`, RMSE **`8.232`**, SSE **`738,798`**) contain a **`~27–30%` slow mode** whose `min/km` travel-time slope is **`2.8×–3.3×`** steeper (`src/check_far_law.py`):
  - `Cycle|30.0`: `19.2 + 3.5d` (fast) vs `24.0 + 11.5d` (slow)
  - `Cycle|27.0`: `19.1 + 3.0d` (fast) vs `22.5 + 10.0d` (slow)
  - `electric_scooter|22.0`: `18.5 + 2.0d` (fast) vs `27.4 + 5.7d` (slow)
  - `Bike|28.0`: `18.4 + 1.7d` (fast) vs `24.9 + 4.9d` (slow)
- Mode gap widens from **`+10.0 min`** (`dist < 1.5 km`) to **`+27.8 min`** (`dist > 3.7 km`).

## 6. Controlled Negative Results
- **Train/test split:** uniform random `0.2993` test fraction across all 10 ID deciles.
- **ID order:** lag `1, 2, 3, 5, 10` residual correlations all within `±0.005`; exact consecutive pairs (`id_diff == 1`, `n = 54,239`) give `r = -0.00022`.
- **Slow-mode trigger scan:** across `35+` candidate features (concurrency `±5/15/30m`, inter-order gaps, trajectory distances, spatial density `100m/500m`, decimal precision, modulo periods, cross-partner overlap) on high-SNR far orders (`dist > 3.0 km`, `n = 939`), zero passed `p < 0.05` (minimum `p = 0.0772`). Across `21` 1D threshold stumps (`n = 1,547`), max `|z| = 2.16`.

## 7. Engineering Post-Mortem: V24 → V25
- Our initial Kaggle T4 run **V24** (`6.080340`) was rejected after diagnostics caught unconstrained Nelder-Mead collapsing all 3 bridges to `[16.4, 16.4, 16.64]` (driving `non-top-8` RMSE from `4.18 → 5.52`, `+862k SSE`).
- **V25** fixes this with locked rotated-frame river geometry, bounded non-overlapping bridges (`[16.6064, 16.5288, 16.4342]` verified on Fold 0), two-stage physics-residual learning (Ridge baseline → GPU CatBoost `d7/d8`, multi-seed LightGBM `L2`/`log+Jensen`, GPU XGBoost `L2`), and group-wise NNLS blending.

# TRIFORGE — Navapur Food Delivery Time Prediction
**AI Confluence 2026 Hackathon · Indian Institute of Technology Guwahati**

- **Team:** `TRIFORGE` (`AIC20260023`) · On-campus IIT Guwahati
- **Standing snapshot (25 Dec 2026, 17:24 IST):** **`#4` On-campus** (`#8` overall, best public RMSE **`4.95221`**)
- **Best verified strictly in-fold 5-fold CV:** **`4.954685`** (`sub_V23_GROUPBLEND_RIVER.csv`)

---

## Verified 5-Fold CV Progression

| Version | 5-Fold CV RMSE | Delta vs V20 Raw | Notes |
| --- | ---: | ---: | --- |
| `base_55m (ridge)` | `4.972172` | `+0.011060` | Linear Ridge baseline |
| `V19_CONSERVATIVE` | `4.965041` | `+0.003929` | Conservative multi-model stack |
| `V20_best_clean (raw)` | `4.961112` | `0.000000` | Physics + river + unmixing |
| `V21_IST_STACK` | `4.9589` | `-0.002212` | `+5:30` IST fix on `Z` timestamps (`5/5` folds vs V19) |
| `V20 clip [6, 182]` | `4.957087` | `-0.004025` | Verified target-range clipping |
| `V22_IST_SUPERSTACK` | `4.955639` | `-0.005474` | Global `Ridge100(V20 + IST Cat/LGB)` + in-fold sine river |
| `V21_MOBILE` | `4.955433` | `-0.005679` | V20 + in-fold smooth-sine river + clip (`5/5` folds) |
| **`V23_GROUPBLEND_RIVER`** | **`4.954685`** | **`-0.006427`** | **Group-wise `V20 + IST_cat` + in-fold sine river + clip (`4/5` folds)** |
| `V24` (rejected) | `6.080340` | `+1.119228` | Post-mortem caught bridge collapse `[16.4, 16.4, 16.64]` |
| `V25_PROVEN_T4` | Pending T4 run | — | Fixed bounded bridges + physics-residual GPU GBDTs |

---

## Core Discoveries (Summary)
1. **3-Partner UTC → IST Fix:** `DMY` (`0.5` rating step), `ISO` (`0.1`), and `ISO_Z` (`0.01`, UTC requiring `+5:30` IST).
2. **Sinusoidal Rider Reconstruction (`rider_fit`):** Greedy label-free matcher recovers **192 rider profiles** from `rating = round_partner(min(c + 0.06·sin(2πw/9 + φ), 5))`.
3. **River-End Spline Drift:** V19's cubic spline diverged `2–4 km` at both ends (`lat < 16.44`, `lat > 16.60`), spiking extreme crossing errors **`6×–10×`**. Fixed via clamped/smooth-sine river + `[6, 182]` clipping.
4. **Uniform `~10%` Noise Floor:** Non-top-8 (`66,479` rows, `85.9%`) sits at `rel_std = 0.097–0.101` across all three partners.
5. **Bimodal Travel-Time Slope Law:** The 8 noisy groups (`10,903` rows, `8.232` RMSE) contain a `~27–30%` slow mode with a **`2.8×–3.3×` steeper `min/km` slope** (`+10.0 min` at `<1.5 km` → `+27.8 min` at `>3.7 km`).
6. **Rigorous Negative Controls:** Ruled out ID-order leakage (`r = -0.00022`), cross-partner overlap, `35+` concurrency/trajectory/density features (`p >= 0.0772`), and `21` 1D stumps (`max |z| = 2.16`).

Full quantitative evidence is in [`docs/DISCOVERIES_AND_EVIDENCE.md`](docs/DISCOVERIES_AND_EVIDENCE.md).

---

## Repository Structure

```text
triforge-navapur-aic2026/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── notebooks/
│   └── TRIFORGE_APEX_V25_PROVEN_T4.ipynb   # Main Kaggle Tesla T4 GPU pipeline
├── src/
│   ├── build_v23_groupblend.py             # Reproduces 4.954685 CV champion
│   ├── build_v22_superstack.py             # Reproduces 4.955639 CV stack
│   ├── map_river_exact.py                  # River error-density & drift mapping
│   ├── gmm_and_hidden_trigger.py           # 2-comp GMM + trajectory/density scan
│   ├── check_far_law.py                    # Travel-time slope law & chi2 tests
│   └── last_chance_scan.py                 # ID lag, cross-partner & stump scan
└── docs/
    ├── DISCOVERIES_AND_EVIDENCE.md         # Judge-facing forensic report
    └── RESULTS_SUMMARY.json                # Machine-readable CV & standings log
```

---

## Reproduction Steps

> Raw competition CSVs (`train.csv`, `test.csv`, `sample_submission.csv`) are intentionally excluded via `.gitignore`.

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run V25 on Kaggle Tesla T4 GPU:**
   - Upload `notebooks/TRIFORGE_APEX_V25_PROVEN_T4.ipynb` to Kaggle.
   - Attach your dataset containing `train.csv`, `test.csv`, and `sample_submission.csv`.
   - Enable **Accelerator → GPU T4 x2**, then click **Save Version → Save & Run All**.
   - Auto-detects input files, checkpoints each fold, runs bounded 3-bridge geometry + physics-residual GPU CatBoost/LightGBM/XGBoost + group-wise NNLS, and exports `sub_TRIFORGE_APEX_V25_PROVEN.csv`.
3. **Reproduce `sub_V23_GROUPBLEND_RIVER.csv` (`4.954685` CV):**
   - Place `data_raw/`, V20 OOF/test arrays (`v20_work/results/`), and V21 IST arrays (`v21_ist_work/`) in the working directory and run:
   ```bash
   python src/build_v23_groupblend.py
   ```
   - Deterministic (`seed=42`), exact `sample_submission` ID order, zero NaNs, verified range `[11.00, 181.00]`.

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls

tr = pd.read_csv('data_raw/train.csv')
te = pd.read_csv('data_raw/test.csv')
ss = pd.read_csv('data_raw/sample_submission.csv')
y = tr['delivery_minutes'].values.astype(float)
n = len(tr)

# Load all available verified OOF/test arrays
oof_v20 = np.load('v20_work/results/oof_v20_best_clean.npy').astype(float)
tst_v20 = np.load('v20_work/results/test_v20_best_clean.npy').astype(float)
oof_mu  = np.load('v20_work/results/oof_v20_mu_clean.npy').astype(float)
tst_mu  = np.load('v20_work/results/test_v20_mu_clean.npy').astype(float)
oof_unm = np.load('v20_work/results/oof_v20_unmix.npy').astype(float)
tst_unm = np.load('v20_work/results/test_v20_unmix.npy').astype(float)

oof_cat = np.load('v21_ist_work/oof_ist_cat.npy').astype(float)
tst_cat = np.load('v21_ist_work/test_ist_cat.npy').astype(float)
oof_lgb = np.load('v21_ist_work/oof_ist_lgb.npy').astype(float)
tst_lgb = np.load('v21_ist_work/test_ist_lgb.npy').astype(float)

def rmse(a, b=y): return float(np.sqrt(np.mean((a - b)**2)))

print("=== INDIVIDUAL MODEL OOF RMSE (raw vs clipped [6,182]) ===")
for name, o in [
    ('V20_best_clean', oof_v20),
    ('V20_mu_clean',   oof_mu),
    ('V20_unmix',      oof_unm),
    ('V21_ist_cat',    oof_cat),
    ('V21_ist_lgb',    oof_lgb),
]:
    print(f"  {name:16s} raw={rmse(o):.6f} | clip[6,182]={rmse(np.clip(o,6,182)):.6f} | max_o={o.max():.2f}")

# Check exact correlations of errors (y - pred) between models!
print("\n=== RESIDUAL CORRELATION MATRIX ===")
cols = {'v20': oof_v20, 'ist_cat': oof_cat, 'ist_lgb': oof_lgb, 'unmix': oof_unm}
R = pd.DataFrame({k: y - np.clip(v, 6, 182) for k, v in cols.items()})
print(R.corr().round(5).to_string())

# Check ISO_Z improvement specifically!
ot = tr['order_time'].astype(str)
fmt = np.where(ot.str.endswith('Z'), 'ISO_Z',
      np.where(ot.str.match(r'^\d{2}-\d{2}-\d{4}'), 'DMY', 'ISO'))
print("\n=== FORMAT RMSE (clipped [6,182]) ===")
for fm in ['DMY', 'ISO', 'ISO_Z']:
    m = fmt == fm
    print(f"  {fm:6s} (n={m.sum():5d}): v20={rmse(np.clip(oof_v20[m],6,182), y[m]):.4f} | cat={rmse(np.clip(oof_cat[m],6,182), y[m]):.4f} | lgb={rmse(np.clip(oof_lgb[m],6,182), y[m]):.4f}")

# Use deterministic 5-fold split
rng = np.random.default_rng(42)
folds = rng.integers(0, 5, size=n)

# Stack candidates (STRICTLY out-of-fold weights!)
X_oof = np.column_stack([oof_v20, oof_cat, oof_lgb])
X_tst = np.column_stack([tst_v20, tst_cat, tst_lgb])

X_oof_c = np.clip(X_oof, 6.0, 182.0)
X_tst_c = np.clip(X_tst, 6.0, 182.0)

X5_oof_c = np.column_stack([np.clip(oof_v20,6,182), np.clip(oof_cat,6,182), np.clip(oof_lgb,6,182),
                            np.clip(oof_mu,6,182), np.clip(oof_unm,6,182)])
X5_tst_c = np.column_stack([np.clip(tst_v20,6,182), np.clip(tst_cat,6,182), np.clip(tst_lgb,6,182),
                            np.clip(tst_mu,6,182), np.clip(tst_unm,6,182)])

def eval_nnls(Xo, Xt, label):
    o = np.zeros(n)
    t = np.zeros(len(te))
    ws = []
    for f in range(5):
        tr_m = folds != f
        va_m = folds == f
        w, _ = nnls(Xo[tr_m], y[tr_m])
        ws.append(w)
        o[va_m] = Xo[va_m] @ w
        t += (Xt @ w) / 5.0
    o = np.clip(o, 6.0, 182.0)
    t = np.clip(t, 6.0, 182.0)
    mw = np.mean(ws, axis=0)
    f_wins = sum(rmse(o[folds==f], y[folds==f]) < rmse(np.clip(oof_v20[folds==f],6,182), y[folds==f]) for f in range(5))
    print(f"  {label:30s}: CV={rmse(o):.6f} (vs v20_clip={rmse(o)-rmse(np.clip(oof_v20,6,182)):+.6f}) | wins={f_wins}/5 | w={np.round(mw,3)}")
    return o, t, mw

def eval_ridge(Xo, Xt, alpha, label):
    o = np.zeros(n)
    t = np.zeros(len(te))
    ws = []
    bs = []
    for f in range(5):
        tr_m = folds != f
        va_m = folds == f
        A = np.column_stack([Xo[tr_m], np.ones(tr_m.sum())])
        reg = np.eye(A.shape[1]) * alpha
        reg[-1, -1] = 0.0
        coef = np.linalg.solve(A.T @ A + reg, A.T @ y[tr_m])
        w, b = coef[:-1], coef[-1]
        ws.append(w); bs.append(b)
        o[va_m] = Xo[va_m] @ w + b
        t += (Xt @ w + b) / 5.0
    o = np.clip(o, 6.0, 182.0)
    t = np.clip(t, 6.0, 182.0)
    mw = np.mean(ws, axis=0)
    f_wins = sum(rmse(o[folds==f], y[folds==f]) < rmse(np.clip(oof_v20[folds==f],6,182), y[folds==f]) for f in range(5))
    print(f"  {label:30s}: CV={rmse(o):.6f} (vs v20_clip={rmse(o)-rmse(np.clip(oof_v20,6,182)):+.6f}) | wins={f_wins}/5 | w={np.round(mw,3)} b={np.mean(bs):+.4f}")
    return o, t, mw

print("\n=== STRICT 5-FOLD STACKING RESULTS (before river-end fix) ===")
o_n3, t_n3, _ = eval_nnls(X_oof_c, X_tst_c, 'NNLS(v20,ist_cat,ist_lgb)')
o_n5, t_n5, _ = eval_nnls(X5_oof_c, X5_tst_c, 'NNLS(v20,cat,lgb,mu,unmix)')
o_r3, t_r3, _ = eval_ridge(X_oof_c, X_tst_c, 100.0, 'Ridge100(v20,ist_cat,ist_lgb)')
o_r5, t_r5, _ = eval_ridge(X5_oof_c, X5_tst_c, 100.0, 'Ridge100(v20,cat,lgb,mu,unmix)')

# Now apply our strictly in-fold 5-parameter smooth-sine river correction on top of the best stack!
# Load V19 riverp to compute V19 crossing indicator
rp = np.load('v19_work/code/riverp.npy')
def rot(P, th):
    c, s = np.cos(th), np.sin(th)
    return P[:,0]*c + P[:,1]*s, -P[:,0]*s + P[:,1]*c
def side_v19(P, p8):
    u, v = rot(P, p8[0])
    z = v / 8.0
    cv = p8[1] + p8[2]*z + p8[3]*z*z + p8[4]*z**3 + p8[5]*np.sin(2*np.pi*v/p8[6] + p8[7])
    return u - cv

R_tr = np.c_[(tr.restaurant_lon - 75.03)*106.6, (tr.restaurant_lat - 16.515)*111.2]
D_tr = np.c_[(tr.drop_lon - 75.03)*106.6, (tr.drop_lat - 16.515)*111.2]
R_te = np.c_[(te.restaurant_lon - 75.03)*106.6, (te.restaurant_lat - 16.515)*111.2]
D_te = np.c_[(te.drop_lon - 75.03)*106.6, (te.drop_lat - 16.515)*111.2]
cr_v19_tr = ((side_v19(R_tr, rp[:8]) * side_v19(D_tr, rp[:8])) < 0).astype(float)
cr_v19_te = ((side_v19(R_te, rp[:8]) * side_v19(D_te, rp[:8])) < 0).astype(float)

# Load sub_V21_MOBILE.csv test predictions to compare diff? Actually better to compute strictly in-fold!
va_key = tr['rider_vehicle'].astype(str) + '|' + tr['rider_age'].astype(str)
top8 = ['Scooty|nan','motorcycle|19.0','motorcycle|22.0','electric_scooter|22.0',
        'Cycle|27.0','Bike|28.0','Cycle|30.0','scooter|18.0']
nt8 = ~va_key.isin(top8).values

rlat_tr, rlon_tr, dlat_tr, dlon_tr = tr.restaurant_lat.values, tr.restaurant_lon.values, tr.drop_lat.values, tr.drop_lon.values
rlat_te, rlon_te, dlat_te, dlon_te = te.restaurant_lat.values, te.restaurant_lon.values, te.drop_lat.values, te.drop_lon.values

# Smooth sine river: lon_river(lat) = a + b*(lat - 16.52) + c*sin(w*(lat - 16.52) + phi)
# Strictly fit inside each fold using non-top-8 rows
def cr_sine_fn(p, la1, lo1, la2, lo2):
    a, b, c, w, phi = p
    r1 = a + b*(la1 - 16.52) + c*np.sin(w*(la1 - 16.52) + phi)
    r2 = a + b*(la2 - 16.52) + c*np.sin(w*(la2 - 16.52) + phi)
    return ((lo1 - r1) * (lo2 - r2)) < 0

def apply_infold_river(base_oof, base_tst, label):
    res = y - base_oof
    o_out = base_oof.copy()
    t_delta = np.zeros(len(te))
    # Use a fast grid + Nelder-Mead on latitude-binned smooth sine (w in [20, 45])
    for f in range(5):
        tr_m = (folds != f) & nt8
        va_m = (folds == f)
        def loss(p):
            dc = cr_sine_fn(p, rlat_tr[tr_m], rlon_tr[tr_m], dlat_tr[tr_m], dlon_tr[tr_m]).astype(float) - cr_v19_tr[tr_m]
            x = dc * base_oof[tr_m]
            denom = np.dot(x, x)
            if denom < 10: return 1e12
            k = np.clip(np.dot(x, res[tr_m]) / denom, -0.5, 0.5)
            return np.sum((res[tr_m] - k * x)**2)
        best_o = None
        for p0 in [
            [75.042, -0.10, 0.014, 30.0, 0.5],
            [75.042, -0.10, 0.014, 38.0, 0.0],
            [75.042, -0.10, 0.016, 26.0, 1.0],
        ]:
            o = minimize(loss, p0, method='Nelder-Mead', options=dict(maxiter=450, xatol=1e-4))
            if best_o is None or o.fun < best_o.fun:
                best_o = o
        pf = best_o.x
        dc_tr = (cr_sine_fn(pf, rlat_tr[tr_m], rlon_tr[tr_m], dlat_tr[tr_m], dlon_tr[tr_m]).astype(float) - cr_v19_tr[tr_m]) * base_oof[tr_m]
        k = float(np.clip(np.dot(dc_tr, res[tr_m]) / (np.dot(dc_tr, dc_tr) + 1e-6), -0.5, 0.5))
        dc_va = (cr_sine_fn(pf, rlat_tr[va_m], rlon_tr[va_m], dlat_tr[va_m], dlon_tr[va_m]).astype(float) - cr_v19_tr[va_m]) * base_oof[va_m]
        dc_te = (cr_sine_fn(pf, rlat_te, rlon_te, dlat_te, dlon_te).astype(float) - cr_v19_te) * base_tst
        o_out[va_m] = np.clip(base_oof[va_m] + k * dc_va, 6.0, 182.0)
        t_delta += (k * dc_te) / 5.0
    t_out = np.clip(base_tst + t_delta, 6.0, 182.0)
    f_wins = sum(rmse(o_out[folds==f], y[folds==f]) < rmse(base_oof[folds==f], y[folds==f]) for f in range(5))
    print(f"  {label:30s}: CV={rmse(o_out):.6f} (vs base={rmse(o_out)-rmse(base_oof):+.6f}) | wins={f_wins}/5")
    return o_out, t_out

# Pick best pre-river stack
best_base_name, best_o, best_t = min(
    [('NNLS3', o_n3, t_n3), ('NNLS5', o_n5, t_n5), ('Ridge3', o_r3, t_r3), ('Ridge5', o_r5, t_r5)],
    key=lambda x: rmse(x[1])
)
print(f"\nBest pre-river stack: {best_base_name} (CV={rmse(best_o):.6f})")

# Also check if we simply blend best_stack with sub_V21_MOBILE's river delta?
# Better: apply exact in-fold sine river AND compare pure V22_IST_RIVER vs direct blend with V21_MOBILE!
o_riv, t_riv = apply_infold_river(best_o, best_t, f'{best_base_name} + in-fold sine river')

# Compare winning candidate against V21_MOBILE?
# Choose lower CV strictly!
if rmse(o_riv) < rmse(best_o):
    fin_o, fin_t, fin_name = o_riv, t_riv, f'{best_base_name}_RIVER'
else:
    fin_o, fin_t, fin_name = best_o, best_t, best_base_name

# Per-fold breakdown vs V20_CLIPPED and vs V20_raw
print(f"\n=== WINNER: {fin_name} | CV={rmse(fin_o):.6f} (vs V20 raw={rmse(fin_o)-rmse(oof_v20):+.6f}, vs V20 clip={rmse(fin_o)-rmse(np.clip(oof_v20,6,182)):+.6f}) ===")
for f in range(5):
    m = folds == f
    print(f"  Fold {f}: v20_clip={rmse(np.clip(oof_v20[m],6,182), y[m]):.5f} -> {fin_name}={rmse(fin_o[m], y[m]):.5f} ({rmse(fin_o[m], y[m])-rmse(np.clip(oof_v20[m],6,182), y[m]):+.5f})")

# Save verified submission CSV
out_path = 'artifacts/file_generation/ttl=63d/output/sub_V22_IST_SUPERSTACK.csv'
sub = pd.DataFrame({'id': te['id'].values, 'delivery_minutes': fin_t})
sub = ss[['id']].merge(sub, on='id', how='left')
assert len(sub) == 33061, f"Wrong length: {len(sub)}"
assert (sub['id'].values == ss['id'].values).all(), "ID mismatch!"
assert np.isfinite(sub['delivery_minutes'].values).all(), "NaN/inf detected!"
assert sub['delivery_minutes'].min() >= 6.0 and sub['delivery_minutes'].max() <= 182.0, "Out of bounds!"
sub.to_csv(out_path, index=False)
print(f"\nSAVED & VERIFIED: {out_path}")
print(f"  rows={len(sub)}, min={sub['delivery_minutes'].min():.2f}, mean={sub['delivery_minutes'].mean():.2f}, max={sub['delivery_minutes'].max():.2f}")

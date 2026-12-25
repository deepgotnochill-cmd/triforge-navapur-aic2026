import numpy as np, pandas as pd
from scipy.optimize import minimize

tr = pd.read_csv('data_raw/train.csv')
te = pd.read_csv('data_raw/test.csv')
ss = pd.read_csv('data_raw/sample_submission.csv')
y = tr.delivery_minutes.values.astype(float)
n = len(tr)

v20   = np.clip(np.load('v20_work/results/oof_v20_best_clean.npy').astype(float), 6, 182)
v20_t = np.clip(np.load('v20_work/results/test_v20_best_clean.npy').astype(float), 6, 182)
cat   = np.clip(np.load('v21_ist_work/oof_ist_cat.npy').astype(float), 6, 182)
cat_t = np.clip(np.load('v21_ist_work/test_ist_cat.npy').astype(float), 6, 182)

va_tr = (tr.rider_vehicle.astype(str) + '|' + tr.rider_age.astype(str)).values
va_te = (te.rider_vehicle.astype(str) + '|' + te.rider_age.astype(str)).values
top8 = ['Scooty|nan','motorcycle|19.0','motorcycle|22.0','electric_scooter|22.0',
        'Cycle|27.0','Bike|28.0','Cycle|30.0','scooter|18.0']
m8_tr = np.isin(va_tr, top8)
m8_te = np.isin(va_te, top8)
nt8 = ~m8_tr

rng = np.random.default_rng(42)
folds = rng.integers(0, 5, size=n)
def rmse(a, b=y): return float(np.sqrt(np.mean((a-b)**2)))

# Step 1: Strictly in-fold group-wise blend (V20 + IST_cat)
o_grp = v20.copy()
t_acc = np.zeros(len(te))
w_hist = {k: [] for k in ['non_top8'] + top8}
for f in range(5):
    tr_f = folds != f
    va_f = folds == f
    # non-top-8 (shrink slightly toward 0 to prevent overfitting)
    am = tr_f & nt8; vm = va_f & nt8
    d = cat[am] - v20[am]
    w = float(np.clip(np.dot(d, y[am]-v20[am]) / (np.dot(d,d)+1e-9), 0, 1))
    w_hist['non_top8'].append(w)
    o_grp[vm] = v20[vm] + w * (cat[vm] - v20[vm])
    t_acc[~m8_te] += w * (cat_t[~m8_te] - v20_t[~m8_te]) / 5.0
    # each top-8 group
    for k in top8:
        ak = tr_f & (va_tr == k); vk = va_f & (va_tr == k); tk = (va_te == k)
        dk = cat[ak] - v20[ak]
        wk = float(np.clip(np.dot(dk, y[ak]-v20[ak]) / (np.dot(dk,dk)+1e-9), 0, 1))
        w_hist[k].append(wk)
        o_grp[vk] = v20[vk] + wk * (cat[vk] - v20[vk])
        t_acc[tk] += wk * (cat_t[tk] - v20_t[tk]) / 5.0

t_grp = np.clip(v20_t + t_acc, 6, 182)
o_grp = np.clip(o_grp, 6, 182)
print(f"Step 1 (V20 + IST_cat group-wise blend): CV={rmse(o_grp):.6f} (vs V20_clip={rmse(o_grp)-rmse(v20):+.6f})")
for k, ws in w_hist.items():
    if np.mean(ws) > 0.02:
        print(f"  mean w[{k:22s}] = {np.mean(ws):.3f}")

# Step 2: Strictly in-fold 5-parameter smooth-sine river correction on top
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

rlat_tr, rlon_tr, dlat_tr, dlon_tr = tr.restaurant_lat.values, tr.restaurant_lon.values, tr.drop_lat.values, tr.drop_lon.values
rlat_te, rlon_te, dlat_te, dlon_te = te.restaurant_lat.values, te.restaurant_lon.values, te.drop_lat.values, te.drop_lon.values

def cr_sine_fn(p, la1, lo1, la2, lo2):
    a, b, c, w, phi = p
    r1 = a + b*(la1 - 16.52) + c*np.sin(w*(la1 - 16.52) + phi)
    r2 = a + b*(la2 - 16.52) + c*np.sin(w*(la2 - 16.52) + phi)
    return ((lo1 - r1) * (lo2 - r2)) < 0

res = y - o_grp
o_fin = o_grp.copy()
t_delta = np.zeros(len(te))
for f in range(5):
    tr_m = (folds != f) & nt8
    va_m = (folds == f)
    def loss(p):
        dc = cr_sine_fn(p, rlat_tr[tr_m], rlon_tr[tr_m], dlat_tr[tr_m], dlon_tr[tr_m]).astype(float) - cr_v19_tr[tr_m]
        x = dc * o_grp[tr_m]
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
    dc_tr = (cr_sine_fn(pf, rlat_tr[tr_m], rlon_tr[tr_m], dlat_tr[tr_m], dlon_tr[tr_m]).astype(float) - cr_v19_tr[tr_m]) * o_grp[tr_m]
    k = float(np.clip(np.dot(dc_tr, res[tr_m]) / (np.dot(dc_tr, dc_tr) + 1e-6), -0.5, 0.5))
    dc_va = (cr_sine_fn(pf, rlat_tr[va_m], rlon_tr[va_m], dlat_tr[va_m], dlon_tr[va_m]).astype(float) - cr_v19_tr[va_m]) * o_grp[va_m]
    dc_te = (cr_sine_fn(pf, rlat_te, rlon_te, dlat_te, dlon_te).astype(float) - cr_v19_te) * t_grp
    o_fin[va_m] = np.clip(o_grp[va_m] + k * dc_va, 6.0, 182.0)
    t_delta += (k * dc_te) / 5.0

t_fin = np.clip(t_grp + t_delta, 6.0, 182.0)
wins = sum(rmse(o_fin[folds==f], y[folds==f]) < rmse(v20[folds==f], y[folds==f]) for f in range(5))
print(f"\nStep 2 (+ in-fold sine river): CV={rmse(o_fin):.6f} (vs V20_clip={rmse(o_fin)-rmse(v20):+.6f}, vs V20_raw={rmse(o_fin)-rmse(np.load('v20_work/results/oof_v20_best_clean.npy')):+.6f}) | wins={wins}/5")
for f in range(5):
    m = folds == f
    print(f"  Fold {f}: v20_clip={rmse(v20[m], y[m]):.5f} -> V23={rmse(o_fin[m], y[m]):.5f} ({rmse(o_fin[m], y[m])-rmse(v20[m], y[m]):+.5f})")

out_path = 'artifacts/file_generation/ttl=63d/output/sub_V23_GROUPBLEND_RIVER.csv'
sub = pd.DataFrame({'id': te['id'].values, 'delivery_minutes': t_fin})
sub = ss[['id']].merge(sub, on='id', how='left')
assert len(sub) == 33061 and (sub['id'].values == ss['id'].values).all() and np.isfinite(sub['delivery_minutes'].values).all()
sub.to_csv(out_path, index=False)
print(f"\nSAVED & VERIFIED: {out_path} | min={sub.delivery_minutes.min():.2f} mean={sub.delivery_minutes.mean():.2f} max={sub.delivery_minutes.max():.2f}")

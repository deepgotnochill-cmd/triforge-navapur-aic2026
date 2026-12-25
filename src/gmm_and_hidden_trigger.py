import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

tr = pd.read_csv('data_raw/train.csv')
te = pd.read_csv('data_raw/test.csv')
oof = np.load('v20_work/results/oof_v20_best_clean.npy')
mu  = np.load('v20_work/results/oof_v20_mu_clean.npy')
y = tr['delivery_minutes'].values.astype(float)

def parse_ts(df):
    ot = df['order_time'].astype(str)
    fmt = np.where(ot.str.endswith('Z'), 'ISO_Z',
          np.where(ot.str.match(r'^\d{2}-\d{2}-\d{4}'), 'DMY', 'ISO'))
    ts = pd.Series(pd.NaT, index=df.index, dtype='datetime64[ns]')
    m_dmy = fmt == 'DMY'
    m_isoz = fmt == 'ISO_Z'
    m_iso = fmt == 'ISO'
    ts[m_dmy] = pd.to_datetime(ot[m_dmy], format='%d-%m-%Y %H:%M')
    ts[m_iso] = pd.to_datetime(ot[m_iso], format='%Y-%m-%d %H:%M:%S')
    ts[m_isoz] = (pd.to_datetime(ot[m_isoz], utc=True) + pd.Timedelta(hours=5, minutes=30)).dt.tz_localize(None)
    return fmt, ts

tr['fmt'], tr['ts'] = parse_ts(tr)
te['fmt'], te['ts'] = parse_ts(te)
tr['ts_sec'] = (tr['ts'].astype('int64') // 10**9).values
te['ts_sec'] = (te['ts'].astype('int64') // 10**9).values
tr['y'] = y
tr['oof'] = oof
tr['mu'] = mu
tr['logr'] = np.log(np.maximum(y, 1e-6) / np.maximum(oof, 1e-6))
tr['res'] = y - oof
tr['va_key'] = tr['rider_vehicle'].astype(str) + '|' + tr['rider_age'].astype(str)
te['va_key'] = te['rider_vehicle'].astype(str) + '|' + te['rider_age'].astype(str)

# 1. Exact 2-component EM GMM on logr for top-8 groups
def fit_gmm2(x, n_iter=60):
    m1, m2 = np.quantile(x, 0.25), np.quantile(x, 0.75)
    s1 = s2 = np.std(x) * 0.6
    p2 = 0.35
    for _ in range(n_iter):
        l1 = (1-p2) * stats.norm.pdf(x, m1, s1)
        l2 = p2 * stats.norm.pdf(x, m2, s2)
        denom = l1 + l2 + 1e-15
        r2 = l2 / denom
        p2 = np.mean(r2)
        m1 = np.sum((1-r2)*x) / np.sum(1-r2)
        m2 = np.sum(r2*x) / np.sum(r2)
        s1 = np.sqrt(np.sum((1-r2)*(x-m1)**2) / np.sum(1-r2) + 1e-6)
        s2 = np.sqrt(np.sum(r2*(x-m2)**2) / np.sum(r2) + 1e-6)
    return m1, s1, m2, s2, p2, r2

top8 = ['Scooty|nan','motorcycle|19.0','motorcycle|22.0','electric_scooter|22.0',
        'Cycle|27.0','Bike|28.0','Cycle|30.0','scooter|18.0']

print("=== EXACT 2-COMPONENT GMM ON LOG(y/oof) ===")
print(f"{'va_key':22s} {'n':>5s} {'p_slow':>6s} {'m_fast':>7s} {'s_fast':>6s} {'m_slow':>7s} {'s_slow':>6s} {'ratio':>6s} {'y_diff':>7s}")
for k in top8:
    sub = tr[tr['va_key'] == k]
    x = sub['logr'].values
    m1, s1, m2, s2, p2, r2 = fit_gmm2(x)
    ratio = np.exp(m2 - m1)
    y_fast = sub['y'].values[r2 < 0.2].mean() if (r2 < 0.2).sum() > 0 else np.nan
    y_slow = sub['y'].values[r2 > 0.8].mean() if (r2 > 0.8).sum() > 0 else np.nan
    print(f"{k:22s} {len(sub):5d} {p2:6.3f} {m1:+7.3f} {s1:6.3f} {m2:+7.3f} {s2:6.3f} {ratio:6.3f} {y_slow-y_fast:7.2f}")

# 2. Check ADDITIVE vs MULTIPLICATIVE gap inside the 4 cleanest groups
clean4 = ['Cycle|30.0', 'electric_scooter|22.0', 'Cycle|27.0', 'Bike|28.0']
print("\n=== ADDITIVE vs MULTIPLICATIVE GAP BY DISTANCE QUARTILE (clean4 combined) ===")
c4 = tr[tr['va_key'].isin(clean4)].copy()
c4['dist'] = np.hypot((c4['drop_lat']-c4['restaurant_lat'])*111.0,
                      (c4['drop_lon']-c4['restaurant_lon'])*111.0*np.cos(np.radians(16.52)))
# Compute per-group posterior r2
c4['r2'] = 0.0
for k in clean4:
    m = c4['va_key'] == k
    _, _, _, _, _, r2 = fit_gmm2(c4.loc[m, 'logr'].values)
    c4.loc[m, 'r2'] = r2

c4['dq'] = pd.qcut(c4['dist'], 4)
for dq, g in c4.groupby('dq', observed=False):
    f = g[g['r2'] < 0.2]
    s = g[g['r2'] > 0.8]
    print(f"  dist {str(dq):18s}: n_f={len(f):3d} y_f={f['y'].mean():5.1f} | n_s={len(s):3d} y_s={s['y'].mean():5.1f} | diff={s['y'].mean()-f['y'].mean():5.1f} | ratio={s['y'].mean()/f['y'].mean():.3f} | p_slow={g['r2'].mean():.3f}")

# 3. Check ALL possible rider-state / congestion / trajectory features on train+test combined!
both = pd.concat([
    tr[['id','fmt','ts_sec','restaurant_lat','restaurant_lon','drop_lat','drop_lon','va_key','rider_rating','order_value','items_count']].assign(is_tr=1),
    te[['id','fmt','ts_sec','restaurant_lat','restaurant_lon','drop_lat','drop_lon','va_key','rider_rating','order_value','items_count']].assign(is_tr=0),
], ignore_index=True)

# Global concurrent orders within +/- 5, 15, 60 min (same format and all formats)
all_ts = np.sort(both['ts_sec'].values)
def count_window(ts_arr, sorted_ref, w_sec):
    return np.searchsorted(sorted_ref, ts_arr + w_sec, 'right') - np.searchsorted(sorted_ref, ts_arr - w_sec, 'left') - 1

c4['glob_5m']  = count_window(c4['ts_sec'].values, all_ts, 300)
c4['glob_30m'] = count_window(c4['ts_sec'].values, all_ts, 1800)

# Same-format concurrent orders within +/- 15 min
c4['fmt_15m'] = 0
for fm in c4['fmt'].unique():
    ref = np.sort(both.loc[both['fmt']==fm, 'ts_sec'].values)
    m = c4['fmt'] == fm
    c4.loc[m, 'fmt_15m'] = count_window(c4.loc[m, 'ts_sec'].values, ref, 900)

# Same-va_key time gaps and distances in train+test combined!
both_sorted = both.sort_values(['va_key', 'ts_sec']).reset_index(drop=True)
g = both_sorted.groupby('va_key')
both_sorted['prev_dt'] = both_sorted['ts_sec'] - g['ts_sec'].shift(1)
both_sorted['next_dt'] = g['ts_sec'].shift(-1) - both_sorted['ts_sec']
both_sorted['prev_drop_to_rest'] = np.hypot(
    (both_sorted['restaurant_lat'] - g['drop_lat'].shift(1))*111.0,
    (both_sorted['restaurant_lon'] - g['drop_lon'].shift(1))*111.0*np.cos(np.radians(16.52))
)
both_sorted['rest_to_next_rest'] = np.hypot(
    (g['restaurant_lat'].shift(-1) - both_sorted['restaurant_lat'])*111.0,
    (g['restaurant_lon'].shift(-1) - both_sorted['restaurant_lon'])*111.0*np.cos(np.radians(16.52))
)
both_sorted['rest_to_prev_rest'] = np.hypot(
    (both_sorted['restaurant_lat'] - g['restaurant_lat'].shift(1))*111.0,
    (both_sorted['restaurant_lon'] - g['restaurant_lon'].shift(1))*111.0*np.cos(np.radians(16.52))
)
both_sorted['drop_to_next_drop'] = np.hypot(
    (g['drop_lat'].shift(-1) - both_sorted['drop_lat'])*111.0,
    (g['drop_lon'].shift(-1) - both_sorted['drop_lon'])*111.0*np.cos(np.radians(16.52))
)
# Exact same minute/day count in va_key
both_sorted['va_15m'] = 0
for k in clean4:
    ref = np.sort(both.loc[both['va_key']==k, 'ts_sec'].values)
    m = both_sorted['va_key'] == k
    both_sorted.loc[m, 'va_15m'] = count_window(both_sorted.loc[m, 'ts_sec'].values, ref, 900)

# Merge back to c4
feat_cols = ['id','prev_dt','next_dt','prev_drop_to_rest','rest_to_next_rest','rest_to_prev_rest','drop_to_next_drop','va_15m']
c4 = c4.merge(both_sorted[feat_cols], on='id', how='left')

# Distance to city center and nearest restaurant neighbor in all data
c4['dist_center'] = np.hypot((c4['restaurant_lat']-16.52)*111.0, (c4['restaurant_lon']-75.05)*111.0*np.cos(np.radians(16.52)))
c4['drop_center'] = np.hypot((c4['drop_lat']-16.52)*111.0, (c4['drop_lon']-75.05)*111.0*np.cos(np.radians(16.52)))

# Local spatial neighbor count of restaurant in combined data
rest_xy = np.column_stack([both['restaurant_lat']*111.0, both['restaurant_lon']*111.0*np.cos(np.radians(16.52))])
tree_r = cKDTree(rest_xy)
c4_rxy = np.column_stack([c4['restaurant_lat']*111.0, c4['restaurant_lon']*111.0*np.cos(np.radians(16.52))])
c4['rest_nn_100m'] = np.array([len(x)-1 for x in tree_r.query_ball_point(c4_rxy, 0.1)])
c4['rest_nn_500m'] = np.array([len(x)-1 for x in tree_r.query_ball_point(c4_rxy, 0.5)])

# Exact same restaurant (round 4) count & same drop (round 4) count
both['r4'] = both['restaurant_lat'].round(4).astype(str) + '_' + both['restaurant_lon'].round(4).astype(str)
r4_cnt = both['r4'].value_counts()
c4['r4'] = c4['restaurant_lat'].round(4).astype(str) + '_' + c4['restaurant_lon'].round(4).astype(str)
c4['r4_cnt'] = c4['r4'].map(r4_cnt)

# Check correlations AND KS p-values against r2 (posterior probability of slow mode!)
test_feats = ['glob_5m','glob_30m','fmt_15m','va_15m',
              'prev_dt','next_dt','prev_drop_to_rest','rest_to_next_rest',
              'rest_to_prev_rest','drop_to_next_drop',
              'dist_center','drop_center','rest_nn_100m','rest_nn_500m','r4_cnt']
print("\n=== CORRELATION & KS-TEST WITH SLOW-MODE POSTERIOR (clean4, n=%d) ===" % len(c4))
for f in test_feats:
    v = c4[f].values.astype(float)
    m = np.isfinite(v)
    r, pr = stats.pearsonr(v[m], c4['r2'].values[m])
    v_fast = v[m & (c4['r2'].values < 0.2)]
    v_slow = v[m & (c4['r2'].values > 0.8)]
    ks, pks = stats.ks_2samp(v_fast, v_slow)
    flag = " <--- HIT!!" if (pr < 0.01 or pks < 0.01) else ""
    print(f"  {f:20s}: r={r:+.4f} (p={pr:.4f}) | KS={ks:.4f} (p={pks:.4f}){flag}")

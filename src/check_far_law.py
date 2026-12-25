import numpy as np
import pandas as pd
from scipy import stats

tr = pd.read_csv('data_raw/train.csv')
oof = np.load('v20_work/results/oof_v20_best_clean.npy')
y = tr['delivery_minutes'].values.astype(float)
ot = tr['order_time'].astype(str)
fmt = np.where(ot.str.endswith('Z'), 'ISO_Z',
      np.where(ot.str.match(r'^\d{2}-\d{2}-\d{4}'), 'DMY', 'ISO'))
ts = pd.Series(pd.NaT, index=tr.index, dtype='datetime64[ns]')
m_dmy, m_isoz, m_iso = fmt=='DMY', fmt=='ISO_Z', fmt=='ISO'
ts[m_dmy] = pd.to_datetime(ot[m_dmy], format='%d-%m-%Y %H:%M')
ts[m_iso] = pd.to_datetime(ot[m_iso], format='%Y-%m-%d %H:%M:%S')
ts[m_isoz] = (pd.to_datetime(ot[m_isoz], utc=True) + pd.Timedelta(hours=5, minutes=30)).dt.tz_localize(None)
tr['fmt'] = fmt
tr['ts'] = ts
tr['ts_sec'] = (ts.astype('int64') // 10**9).values
tr['y'] = y
tr['oof'] = oof
tr['res'] = y - oof
tr['logr'] = np.log(np.maximum(y, 1e-6) / np.maximum(oof, 1e-6))
tr['dist'] = np.hypot((tr['drop_lat']-tr['restaurant_lat'])*111.0,
                      (tr['drop_lon']-tr['restaurant_lon'])*111.0*np.cos(np.radians(16.52)))
tr['va_key'] = tr['rider_vehicle'].astype(str) + '|' + tr['rider_age'].astype(str)

clean4 = ['Cycle|30.0', 'electric_scooter|22.0', 'Cycle|27.0', 'Bike|28.0']
c4 = tr[tr['va_key'].isin(clean4)].copy()
c4_far = c4[c4['dist'] > 3.0].copy()
c4_far['is_slow'] = (c4_far['logr'] > 0.05).astype(int)

print(f"=== CLEAN4 FAR ORDERS (dist > 3.0 km): n={len(c4_far)} ===")
print(f"P(is_slow) = {c4_far['is_slow'].mean():.4f} ({c4_far['is_slow'].sum()} / {len(c4_far)})")
print(f"RMSE on c4_far: {np.sqrt(np.mean(c4_far['res']**2)):.3f}, SSE={np.sum(c4_far['res']**2):,.0f}")

# Check exact travel time slope by mode AND by vehicle!
print("\n=== LINEAR FIT y = a + b * dist FOR FAST vs SLOW (per clean4 group) ===")
for k in clean4:
    g = c4[c4['va_key']==k]
    f = g[g['logr'] < 0.05]
    s = g[g['logr'] >= 0.05]
    # Fit on far or all with clear separation
    af, bf = np.polyfit(f['dist'], f['y'], 1)
    as_, bs = np.polyfit(s['dist'], s['y'], 1)
    print(f"  {k:22s} | FAST: y={af:5.1f} + {bf:4.2f}*d (n={len(f):3d}) | SLOW: y={as_:5.1f} + {bs:4.2f}*d (n={len(s):3d}) | slope_ratio={bs/bf:.2f}")

# High-SNR check: does ANY binary or binned feature change P(is_slow) on c4_far?
print("\n=== HIGH-SNR P(is_slow) ON CLEAN4 FAR (n=%d) ===" % len(c4_far))
c4_far['hour'] = c4_far['ts'].dt.hour
c4_far['dow'] = c4_far['ts'].dt.dayofweek
c4_far['month'] = c4_far['ts'].dt.month
c4_far['day'] = c4_far['ts'].dt.day
c4_far['minute'] = c4_far['ts'].dt.minute
c4_far['val_per_item'] = c4_far['order_value'] / np.maximum(c4_far['items_count'], 1)

def check_cat(col):
    g = c4_far.groupby(col, dropna=False)['is_slow'].agg(['count','mean'])
    g = g[g['count'] >= 15]
    if len(g) < 2: return
    # chi2 test
    ct = pd.crosstab(c4_far[col], c4_far['is_slow'])
    ct = ct[ct.sum(axis=1) >= 15]
    if ct.shape[0] < 2: return
    chi2, p, _, _ = stats.chi2_contingency(ct)
    print(f"  {col:16s}: chi2={chi2:6.2f}, p={p:.4f} | min={g['mean'].min():.3f}, max={g['mean'].max():.3f}")

for col in ['va_key','fmt','cuisine','payment_method','items_count','month','dow']:
    check_cat(col)

# Bin numeric features into quartiles
for col in ['hour','minute','day','id','ts_sec','dist','restaurant_lat','restaurant_lon',
            'drop_lat','drop_lon','restaurant_rating','order_value','val_per_item']:
    c4_far['_b'] = pd.qcut(c4_far[col], 5, duplicates='drop')
    ct = pd.crosstab(c4_far['_b'], c4_far['is_slow'])
    chi2, p, _, _ = stats.chi2_contingency(ct)
    rates = c4_far.groupby('_b', observed=False)['is_slow'].mean().values
    flag = " <--- HIT!!" if p < 0.02 else ""
    print(f"  {col:16s}: chi2={chi2:6.2f}, p={p:.4f} | rates={np.round(rates,3)}{flag}")

# Check exact distribution of delivery_minutes in fast vs slow for c4_far
print("\n=== CHECKING IF FAST AND SLOW ARE PURE SEPARATE DISTRIBUTIONS (dist in [3.5, 4.5]) ===")
sub = c4[(c4['dist'] >= 3.5) & (c4['dist'] <= 4.5)]
bins = np.arange(10, 85, 5)
hist, _ = np.histogram(sub['y'], bins=bins)
for b0, b1, c in zip(bins[:-1], bins[1:], hist):
    bar = '#' * (c // 2)
    print(f"  [{b0:2d},{b1:2d}): {c:3d} {bar}")

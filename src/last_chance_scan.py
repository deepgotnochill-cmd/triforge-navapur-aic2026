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
tr['dlat'] = (tr['drop_lat'] - tr['restaurant_lat']) * 111.0
tr['dlon'] = (tr['drop_lon'] - tr['restaurant_lon']) * 111.0 * np.cos(np.radians(16.52))
tr['dist'] = np.hypot(tr['dlat'], tr['dlon'])
tr['manhattan'] = np.abs(tr['dlat']) + np.abs(tr['dlon'])
tr['mh_ratio'] = tr['manhattan'] / np.maximum(tr['dist'], 1e-4)
tr['bearing'] = np.arctan2(tr['dlon'], tr['dlat'])
tr['va_key'] = tr['rider_vehicle'].astype(str) + '|' + tr['rider_age'].astype(str)

# 1. Check id-adjacent residual correlation (GLOBAL, across all 77,382 rows!)
tr_id = tr.sort_values('id').reset_index(drop=True)
id_diff = np.diff(tr_id['id'].values)
for lag in [1, 2, 3, 5, 10]:
    r = np.corrcoef(tr_id['logr'].values[:-lag], tr_id['logr'].values[lag:])[0,1]
    print(f"GLOBAL id-lag {lag:2d} logr corr: {r:+.5f}")

# Check exact consecutive ids (id_diff == 1)
m_adj = id_diff == 1
r_adj = np.corrcoef(tr_id['logr'].values[:-1][m_adj], tr_id['logr'].values[1:][m_adj])[0,1]
print(f"GLOBAL id_diff==1 (n={m_adj.sum()}) logr corr: {r_adj:+.5f}")

# 2. Check CROSS-FORMAT SAME RIDER inside clean4!
# E.g. in Cycle|27.0 (DMY, rrat=4.5), is there a bicycle|27.0 (ISO) or BICYCLE|27.0 (ISO_Z) at the SAME time?
print("\n=== CHECKING IF OTHER PARTNERS EXIST FOR clean4 (age=27,28,30,22) ===")
for veh_group, age in [('cycle|bicycle|BICYCLE', 27.0), ('cycle|bicycle|BICYCLE', 30.0), ('electric|E-SCOOTER|EV', 22.0), ('bike|motor|MOTOR', 28.0)]:
    m = (tr['rider_age']==age) & tr['rider_vehicle'].str.contains(veh_group, case=False, na=False)
    print(f"  age={age}, veh~{veh_group}:")
    print(tr[m].groupby(['fmt','rider_vehicle']).agg(n=('y','size'), rmse=('res', lambda s: np.sqrt(np.mean(s**2))), rel_std=('logr','std')).to_string())

# 3. Check 2D decision-stump scan across ALL clean4 rows (dist > 2.0 km) on geometric + raw features!
clean4 = ['Cycle|30.0', 'electric_scooter|22.0', 'Cycle|27.0', 'Bike|28.0']
c4 = tr[tr['va_key'].isin(clean4) & (tr['dist'] > 2.0)].copy()
c4['is_slow'] = (c4['logr'] > 0.05).astype(int)
c4['mid_lat'] = 0.5*(c4['restaurant_lat'] + c4['drop_lat'])
c4['mid_lon'] = 0.5*(c4['restaurant_lon'] + c4['drop_lon'])
c4['val_per_item'] = c4['order_value'] / np.maximum(c4['items_count'], 1)
c4['val_per_km'] = c4['order_value'] / np.maximum(c4['dist'], 0.1)
c4['rest_lon_minus_lat'] = c4['restaurant_lon'] - 75.05 - (c4['restaurant_lat'] - 16.52)*0.4
c4['drop_lon_minus_lat'] = c4['drop_lon'] - 75.05 - (c4['drop_lat'] - 16.52)*0.4
c4['dir_ew'] = c4['dlon']
c4['dir_ns'] = c4['dlat']

stump_feats = [
    'restaurant_lat','restaurant_lon','drop_lat','drop_lon','mid_lat','mid_lon',
    'dlat','dlon','dist','manhattan','mh_ratio','bearing','rest_lon_minus_lat','drop_lon_minus_lat',
    'order_value','items_count','val_per_item','val_per_km','restaurant_rating',
    'ts_sec','id'
]

print(f"\n=== BEST 1D THRESHOLD STUMP ON clean4 (dist>2km, n={len(c4)}, base P={c4['is_slow'].mean():.3f}) ===")
best_list = []
y_bin = c4['is_slow'].values
for f in stump_feats:
    x = c4[f].values
    best_z = 0
    best_t = None
    best_p0 = best_p1 = 0
    for q in np.linspace(0.05, 0.95, 19):
        t = np.quantile(x, q)
        m = x <= t
        if m.sum() < 40 or (~m).sum() < 40:
            continue
        p0, p1 = y_bin[m].mean(), y_bin[~m].mean()
        p = y_bin.mean()
        se = np.sqrt(p*(1-p)*(1/m.sum() + 1/(~m).sum()))
        z = abs(p1 - p0) / (se + 1e-12)
        if z > best_z:
            best_z, best_t, best_p0, best_p1 = z, t, p0, p1
    best_list.append((best_z, f, best_t, best_p0, best_p1))
best_list.sort(reverse=True)
for z, f, t, p0, p1 in best_list[:10]:
    print(f"  {f:20s} z={z:5.2f} | <= {t:10.4f}: {p0:.3f} vs >: {p1:.3f}")

# 4. Check GLOBAL restaurant-level or drop-level anomaly (round 3 grid) on ALL 77,382 rows!
print("\n=== CHECKING WORST 10 SPATIAL CELLS (round 2 ~1.1km) BY RMSE (non-top-8, n>=200) ===")
top8 = ['Scooty|nan','motorcycle|19.0','motorcycle|22.0','electric_scooter|22.0',
        'Cycle|27.0','Bike|28.0','Cycle|30.0','scooter|18.0']
nt8 = tr[~tr['va_key'].isin(top8)].copy()
nt8['cell'] = nt8['restaurant_lat'].round(2).astype(str) + ',' + nt8['restaurant_lon'].round(2).astype(str)
cg = nt8.groupby('cell').agg(n=('y','size'), mean_res=('res','mean'), rmse=('res', lambda s: np.sqrt(np.mean(s**2))), rel_std=('logr','std'))
cg = cg[cg['n']>=200].sort_values('rmse', ascending=False)
print(cg.head(10).to_string())

print("\n=== CHECKING WORST 10 DROP CELLS (round 2 ~1.1km) BY |mean_res| (non-top-8, n>=200) ===")
nt8['dcell'] = nt8['drop_lat'].round(2).astype(str) + ',' + nt8['drop_lon'].round(2).astype(str)
dcg = nt8.groupby('dcell').agg(n=('y','size'), mean_res=('res','mean'), rmse=('res', lambda s: np.sqrt(np.mean(s**2))), rel_std=('logr','std'))
dcg = dcg[dcg['n']>=200]
print(dcg.reindex(dcg['mean_res'].abs().sort_values(ascending=False).index).head(10).to_string())

# 5. Check whether ANY exact (restaurant_lat, restaurant_lon) has HUGE mean residual or variance (non-top-8)
print("\n=== CHECKING EXACT (rlat, rlon) HOTSPOTS (non-top-8, n>=50) ===")
rg = nt8.groupby(['restaurant_lat','restaurant_lon']).agg(n=('y','size'), mean_res=('res','mean'), rmse=('res', lambda s: np.sqrt(np.mean(s**2))))
rg = rg[rg['n']>=50]
print(f"Total exact restaurants with n>=50: {len(rg)}")
if len(rg) > 0:
    print(rg.reindex(rg['mean_res'].abs().sort_values(ascending=False).index).head(8).to_string())

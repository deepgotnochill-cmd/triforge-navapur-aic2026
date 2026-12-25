import numpy as np
import pandas as pd

tr = pd.read_csv('data_raw/train.csv')
oof = np.load('v20_work/results/oof_v20_best_clean.npy')
y = tr['delivery_minutes'].values.astype(float)
tr['y'] = y
tr['oof'] = oof
tr['res'] = y - oof
tr['rel'] = tr['res'] / np.maximum(oof, 1.0)
tr['logr'] = np.log(np.maximum(y, 1e-6) / np.maximum(oof, 1e-6))
tr['va_key'] = tr['rider_vehicle'].astype(str) + '|' + tr['rider_age'].astype(str)

top8 = ['Scooty|nan','motorcycle|19.0','motorcycle|22.0','electric_scooter|22.0',
        'Cycle|27.0','Bike|28.0','Cycle|30.0','scooter|18.0']
nt8 = tr[~tr['va_key'].isin(top8)].copy()

# Load V19 river params
rp = np.load('v19_work/code/riverp.npy', allow_pickle=True)
print("V19 riverp.npy:", rp)

# Check extreme outliers in non-top-8: false crossings (logr < -0.28) vs missed crossings (logr > +0.28)
fn = nt8[nt8['logr'] > 0.28].copy()   # actual MUCH slower than V20 predicted (missed crossing or missed bend)
fp = nt8[nt8['logr'] < -0.28].copy()  # actual MUCH faster than V20 predicted (false crossing)
print(f"\nNon-top-8 extreme tails (|logr| > 0.28): FN={len(fn)}, FP={len(fp)} (out of {len(nt8)})")
print(f"SSE in FN: {np.sum(fn['res']**2):,.0f} | SSE in FP: {np.sum(fp['res']**2):,.0f} | Combined: {np.sum(fn['res']**2)+np.sum(fp['res']**2):,.0f}")

# Check latitude distribution of FN and FP (midpoint latitude)
nt8['mid_lat'] = 0.5 * (nt8['restaurant_lat'] + nt8['drop_lat'])
nt8['mid_lon'] = 0.5 * (nt8['restaurant_lon'] + nt8['drop_lon'])
nt8['min_lon'] = np.minimum(nt8['restaurant_lon'], nt8['drop_lon'])
nt8['max_lon'] = np.maximum(nt8['restaurant_lon'], nt8['drop_lon'])
nt8['span_lon'] = nt8['max_lon'] - nt8['min_lon']

# Check V19's river function using lat_bins from 16.36 to 16.68
print("\n=== RIVER-ERROR DENSITY BY LATITUDE BAND (step 0.015 deg) ===")
print(f"{'lat_band':15s} {'n':>5s} {'FN':>4s} {'FP':>4s} {'FN%':>6s} {'FP%':>6s} {'mean_res':>8s} {'FN_mid_lon':>10s} {'FP_mid_lon':>10s}")
edges = np.arange(16.37, 16.67, 0.015)
for lo, hi in zip(edges[:-1], edges[1:]):
    g = nt8[(nt8['mid_lat'] >= lo) & (nt8['mid_lat'] < hi)]
    if len(g) < 50:
        continue
    gfn = g[g['logr'] > 0.28]
    gfp = g[g['logr'] < -0.28]
    fn_lon = f"{gfn['mid_lon'].median():.4f}" if len(gfn) >= 3 else "   -  "
    fp_lon = f"{gfp['mid_lon'].median():.4f}" if len(gfp) >= 3 else "   -  "
    flag = " <<<" if (len(gfn)+len(gfp))/len(g) > 0.015 or abs(g['res'].mean()) > 0.20 else ""
    print(f"[{lo:6.3f},{hi:6.3f}) {len(g):5d} {len(gfn):4d} {len(gfp):4d} {100*len(gfn)/len(g):5.2f}% {100*len(gfp)/len(g):5.2f}% {g['res'].mean():+8.3f} {fn_lon:>10s} {fp_lon:>10s}{flag}")

# Print exact segment endpoints for the worst FN/FP inside 16.46-16.51 hotspot!
print("\n=== WORST SEGMENTS WITH mid_lat IN [16.45, 16.52] (|logr|>0.30) ===")
hs = nt8[(nt8['mid_lat'] >= 16.45) & (nt8['mid_lat'] <= 16.52) & (nt8['logr'].abs() > 0.30)].copy()
hs = hs.reindex(hs['res'].abs().sort_values(ascending=False).index)
cols = ['restaurant_lat','restaurant_lon','drop_lat','drop_lon','y','oof','res','logr']
print(f"Total hotspot extreme rows: {len(hs)}, SSE={np.sum(hs['res']**2):,.0f}")
print(hs[cols].head(20).to_string())

# Now inspect south end (mid_lat < 16.44) and north end (mid_lat > 16.60)
print("\n=== SOUTH END SEGMENTS (mid_lat < 16.44, |logr|>0.28) ===")
se = nt8[(nt8['mid_lat'] < 16.44) & (nt8['logr'].abs() > 0.28)].copy()
se = se.reindex(se['res'].abs().sort_values(ascending=False).index)
print(f"Total south extreme rows: {len(se)}, SSE={np.sum(se['res']**2):,.0f}")
print(se[cols].head(15).to_string())

print("\n=== NORTH END SEGMENTS (mid_lat > 16.60, |logr|>0.28) ===")
ne = nt8[(nt8['mid_lat'] > 16.60) & (nt8['logr'].abs() > 0.28)].copy()
ne = ne.reindex(ne['res'].abs().sort_values(ascending=False).index)
print(f"Total north extreme rows: {len(ne)}, SSE={np.sum(ne['res']**2):,.0f}")
print(ne[cols].head(15).to_string())

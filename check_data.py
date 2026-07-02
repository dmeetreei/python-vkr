import sys
sys.path.insert(0, '.')
import pandas as pd
from modules.reader import RinexReader

# Observation
r = RinexReader('data/1test.26o')
df = r.read_observation_file()
print(f'Obs epochs: {len(df)}')

row0 = df.iloc[0]
print(f'1st epoch time: {row0["time"]}')
print(f'Sat count: {row0["sat_count"]}')

c1_cols = [c for c in df.columns if c.startswith('C1_')]
present = [c for c in c1_cols if not pd.isna(row0[c])]
print(f'Sats present in 1st epoch: {present}')

gps_sats = [c.replace('C1_', '') for c in present if c.startswith('C1_G')]
print(f'GPS sats: {gps_sats}')

# NAV (7 Jan)
r2 = RinexReader('data/BRDM00DLR_S_20260070000_01D_MN.26n')
nav = r2.read_nav_file()
print(f'\nNAV records: {len(nav)}')
by_sys = nav['PRN'].str[0].value_counts()
print(f'By system:\n{by_sys}')

gps_nav = nav[nav['PRN'].str.startswith('G')]
print(f'GPS NAV records: {len(gps_nav)}, PRNs: {sorted(gps_nav["PRN"].unique())}')
print(f'GPS toc range: {gps_nav["toc"].min()} to {gps_nav["toc"].max()}')

# Check if GPS sats from 1st epoch have ephemeris
t0 = row0['time']
print(f'\nEpoch time: {t0}')
for s in gps_sats:
    g_eph = gps_nav[gps_nav['PRN'] == s]
    if len(g_eph) > 0:
        toc0 = g_eph.iloc[0]['toc']
        # find closest to t0
        best = min(g_eph.iterrows(), key=lambda x: abs((t0 - x[1]['toc']).total_seconds()))
        diff = abs((t0 - best[1]['toc']).total_seconds())
        print(f'  {s}: {len(g_eph)} recs, closest dt={diff:.0f}s {"OK" if diff<7200 else "TOO FAR"}')
    else:
        print(f'  {s}: NO EPHEMERIS')

# Check all GPS PRNs in NAV — are they all present?
gps_prns_in_nav = set(gps_nav['PRN'])
gps_prns_in_obs = set(c.replace('C1_', '') for c in df.columns if c.startswith('C1_G'))
print(f'\nGPS in OBS: {sorted(gps_prns_in_obs)}')
print(f'GPS in NAV: {sorted(gps_prns_in_nav)}')
print(f'Overlap: {sorted(gps_prns_in_obs & gps_prns_in_nav)}')
print(f'Missing from NAV: {sorted(gps_prns_in_obs - gps_prns_in_nav)}')
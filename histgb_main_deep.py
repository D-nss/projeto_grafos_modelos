import os, csv, warnings
import pandas as pd
import numpy as np
from collections import defaultdict
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import KFold
warnings.filterwarnings('ignore')

BASE       = os.path.dirname(os.path.abspath(__file__))
GLOBAL_AVG = 6.2
K_SMOOTH   = 10

print("=" * 70)
print("MODELO 2b — HGB_main e HGB_deep")
print("  4 combinações: COM/SEM data leak × main/deep")
print("=" * 70)

df_base = pd.read_csv(f'{BASE}/etapa3_dataset.csv')
crew_df = pd.read_csv(f'{BASE}/imdb_crew_features.csv')
basics  = pd.read_csv(f'{BASE}/imdb_basics_features.csv')
ratings = pd.read_csv(f'{BASE}/imdb_ratings_features.csv')

df = df_base.merge(basics,  on='movie_id', how='left')
df = df.merge(ratings, on='movie_id', how='left')
df = df.dropna(subset=['rating']).reset_index(drop=True)
n  = len(df)
y  = df['rating'].values
print(f"  Filmes: {n:,}")

crew_map_dir = defaultdict(list)
crew_map_wri = defaultdict(list)
crew_map_all = defaultdict(list)
for _, row in crew_df.iterrows():
    tc   = row['tconst']
    dirs = [p.strip() for p in str(row['directors']).split(',')
            if p.strip() and str(row['directors']) not in ['nan', '\\N']]
    wris = [p.strip() for p in str(row['writers']).split(',')
            if p.strip() and str(row['writers']) not in ['nan', '\\N']]
    crew_map_dir[tc] = dirs
    crew_map_wri[tc] = wris
    crew_map_all[tc] = list(set(dirs + wris))

STATIC_FEATURES = [
    'cast_deg_max', 'cast_pr_max', 'community_avg_rating', 'cast_pr_mean',
    'cast_bc_mean', 'year_proxy', 'cast_bc_max', 'n_distinct_comms',
    'cast_deg_mean', 'community_size', 'community_entropy', 'community_std_rating',
    'n_cast', 'genre_drama', 'genre_comedy', 'genre_action',
    'genre_crime', 'genre_romance', 'genre_thriller', 'genre_adventure',
    'genre_horror', 'genre_mystery', 'genre_fantasy', 'genre_biography',
    'genre_sci_fi', 'genre_animation', 'genre_family', 'genre_history',
]
for col in ['start_year', 'runtime_minutes', 'log_num_votes']:
    if col in df.columns:
        STATIC_FEATURES.append(col)

df[STATIC_FEATURES] = df[STATIC_FEATURES].fillna(df[STATIC_FEATURES].median())
X_static = df[STATIC_FEATURES].values.astype(np.float32)

def compute_loo_features(idxs, stats_dir, stats_wri, stats_all, is_train):
    rows = []
    for i in idxs:
        tc = df.iloc[i]['movie_id']
        r  = y[i]

        def loo_mean(pids, stats):
            vals = []
            for p in pids:
                if p not in stats:
                    vals.append(GLOBAL_AVG)
                    continue
                s, c = stats[p]
                if is_train:
                    s -= r; c -= 1
                vals.append((s + K_SMOOTH * GLOBAL_AVG) / (c + K_SMOOTH) if c > 0 else GLOBAL_AVG)
            return vals

        dv = loo_mean(crew_map_dir[tc], stats_dir)
        wv = loo_mean(crew_map_wri[tc], stats_wri)
        av = loo_mean(crew_map_all[tc], stats_all)

        dir_avg = np.mean(dv) if dv else GLOBAL_AVG
        dir_max = max(dv)     if dv else GLOBAL_AVG
        wri_avg = np.mean(wv) if wv else GLOBAL_AVG
        all_avg = np.mean(av) if av else GLOBAL_AVG
        all_max = max(av)     if av else GLOBAL_AVG
        all_std = np.std(av)  if len(av) > 1 else 0.0
        rows.append([dir_avg, dir_max, wri_avg, all_avg, all_max, all_std])
    return np.array(rows, dtype=np.float32)

HGB_MAIN = dict(max_iter=500, learning_rate=0.03, max_depth=6,
                min_samples_leaf=15, l2_regularization=0.1, random_state=42)
HGB_DEEP = dict(max_iter=400, learning_rate=0.05, max_depth=8,
                min_samples_leaf=10, l2_regularization=0.05, random_state=42)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

g_dir = defaultdict(lambda: [0., 0])
g_wri = defaultdict(lambda: [0., 0])
g_all = defaultdict(lambda: [0., 0])
for i in range(n):
    tc = df.iloc[i]['movie_id']
    r  = y[i]
    for p in crew_map_dir[tc]: g_dir[p][0] += r; g_dir[p][1] += 1
    for p in crew_map_wri[tc]: g_wri[p][0] += r; g_wri[p][1] += 1
    for p in crew_map_all[tc]: g_all[p][0] += r; g_all[p][1] += 1

def run(params, label, leak_mode):
    print(f"\n[{leak_mode} LEAK] {label}")
    oof = np.zeros(n)

    if leak_mode == 'COM':
        for fold, (tr, val) in enumerate(kf.split(np.arange(n))):
            L_tr  = compute_loo_features(tr,  g_dir, g_wri, g_all, is_train=True)
            L_val = compute_loo_features(val, g_dir, g_wri, g_all, is_train=False)
            X_tr  = np.hstack([X_static[tr],  L_tr])
            X_val = np.hstack([X_static[val], L_val])
            m = HistGradientBoostingRegressor(**params)
            m.fit(X_tr, y[tr])
            oof[val] = m.predict(X_val)
            print(f"  Fold {fold+1}/5  R²={r2_score(y[val], oof[val]):.4f}")
    else:
        for fold, (tr, val) in enumerate(kf.split(np.arange(n))):
            f_dir = defaultdict(lambda: [0., 0])
            f_wri = defaultdict(lambda: [0., 0])
            f_all = defaultdict(lambda: [0., 0])
            for i in tr:
                tc = df.iloc[i]['movie_id']
                r  = y[i]
                for p in crew_map_dir[tc]: f_dir[p][0] += r; f_dir[p][1] += 1
                for p in crew_map_wri[tc]: f_wri[p][0] += r; f_wri[p][1] += 1
                for p in crew_map_all[tc]: f_all[p][0] += r; f_all[p][1] += 1
            L_tr  = compute_loo_features(tr,  f_dir, f_wri, f_all, is_train=True)
            L_val = compute_loo_features(val, f_dir, f_wri, f_all, is_train=False)
            X_tr  = np.hstack([X_static[tr],  L_tr])
            X_val = np.hstack([X_static[val], L_val])
            m = HistGradientBoostingRegressor(**params)
            m.fit(X_tr, y[tr])
            oof[val] = m.predict(X_val)
            print(f"  Fold {fold+1}/5  R²={r2_score(y[val], oof[val]):.4f}")

    r2   = r2_score(y, oof)
    rmse = np.sqrt(mean_squared_error(y, oof))
    print(f"  → R²={r2:.4f}  RMSE={rmse:.4f}")
    return r2, rmse, oof

r2_main_leak,  rmse_main_leak,  oof_main_leak  = run(HGB_MAIN, 'HGB_main', 'COM')
r2_main_clean, rmse_main_clean, oof_main_clean = run(HGB_MAIN, 'HGB_main', 'SEM')
r2_deep_leak,  rmse_deep_leak,  oof_deep_leak  = run(HGB_DEEP, 'HGB_deep', 'COM')
r2_deep_clean, rmse_deep_clean, oof_deep_clean = run(HGB_DEEP, 'HGB_deep', 'SEM')

print(f"\n{'='*70}")
print(f"  {'Modelo':<35} {'R²':>7}  {'RMSE':>7}  {'ΔR² (leak-clean)':>17}")
print(f"  {'-'*70}")
for label, r2_l, rmse_l, r2_c, rmse_c in [
    ('HGB_main', r2_main_leak, rmse_main_leak, r2_main_clean, rmse_main_clean),
    ('HGB_deep', r2_deep_leak, rmse_deep_leak, r2_deep_clean, rmse_deep_clean),
]:
    print(f"  {label + ' — COM leak':<35} {r2_l:>7.4f}  {rmse_l:>7.4f}")
    print(f"  {label + ' — SEM leak':<35} {r2_c:>7.4f}  {rmse_c:>7.4f}  {r2_l-r2_c:>+17.4f}")
    print(f"  {'-'*70}")
print(f"{'='*70}")

out = df[['movie_id', 'title', 'rating']].copy()
out['oof_main_com_leak']  = oof_main_leak
out['oof_main_sem_leak']  = oof_main_clean
out['oof_deep_com_leak']  = oof_deep_leak
out['oof_deep_sem_leak']  = oof_deep_clean
out.to_csv(f'{BASE}/histgb_main_deep_predicoes.csv', index=False)

with open(f'{BASE}/histgb_main_deep_resultados.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['modelo', 'R2', 'RMSE', 'data_leak'])
    w.writeheader()
    for row in [
        {'modelo': 'HGB_main (com leak)', 'R2': round(r2_main_leak,  4), 'RMSE': round(rmse_main_leak,  4), 'data_leak': 'Sim'},
        {'modelo': 'HGB_main (sem leak)', 'R2': round(r2_main_clean, 4), 'RMSE': round(rmse_main_clean, 4), 'data_leak': 'Não'},
        {'modelo': 'HGB_deep (com leak)', 'R2': round(r2_deep_leak,  4), 'RMSE': round(rmse_deep_leak,  4), 'data_leak': 'Sim'},
        {'modelo': 'HGB_deep (sem leak)', 'R2': round(r2_deep_clean, 4), 'RMSE': round(rmse_deep_clean, 4), 'data_leak': 'Não'},
    ]:
        w.writerow(row)

print("\nSalvo: histgb_main_deep_predicoes.csv | histgb_main_deep_resultados.csv")

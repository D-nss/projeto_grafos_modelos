import os, re, json, warnings, csv, time
import pandas as pd
import numpy as np
from collections import Counter, defaultdict
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')

t0         = time.time()
BASE       = os.path.dirname(os.path.abspath(__file__))
GLOBAL_AVG = 6.2
K_SMOOTH   = 10

print("=" * 70)
print("MODELO X — Ridge Regression (features do Ensemble, COM + SEM leak)")
print("=" * 70)

df_base = pd.read_csv(f'{BASE}/etapa3_dataset.csv')
crew_df = pd.read_csv(f'{BASE}/imdb_crew_features.csv')
basics  = pd.read_csv(f'{BASE}/imdb_basics_features.csv')
ratings = pd.read_csv(f'{BASE}/imdb_ratings_features.csv')
ep1     = pd.read_csv(f'{BASE}/etapa1_persons_communities.csv')

with open(f'{BASE}/louvain_clean_result.json') as f:
    lou_data = json.load(f)
assignments = lou_data['assignments']
comm_sizes  = Counter(assignments.values())

graph_films   = set(df_base['movie_id'])
graph_persons = set(ep1['person_id'])

df = df_base.merge(basics,  on='movie_id', how='left')
df = df.merge(ratings, on='movie_id', how='left')
df = df.dropna(subset=['rating']).reset_index(drop=True)
y_full = df['rating'].values
n = len(df)
print(f"  Filmes: {n:,}  |  Profissionais no grafo: {len(graph_persons):,}")

tmdb_raw = pd.read_csv(
    f'{BASE}/TMDB_movie_dataset_v11.csv',
    usecols=['id','imdb_id','production_companies','production_countries',
             'genres','keywords','spoken_languages','original_language',
             'budget','revenue','popularity','release_date','runtime',
             'homepage','tagline','overview'],
    on_bad_lines='skip', engine='python')
tmdb = tmdb_raw[tmdb_raw['imdb_id'].notna()].copy()
tmdb['imdb_id'] = tmdb['imdb_id'].str.strip()
tmdb = tmdb.sort_values('id').drop_duplicates('imdb_id')
df = df.merge(tmdb.drop(columns='id'), left_on='movie_id', right_on='imdb_id', how='left')
print(f"  TMDB match: {df['imdb_id'].notna().sum():,} / {n:,}")

df['log_budget']      = np.log1p(df['budget'].fillna(0).clip(lower=0))
df['log_revenue']     = np.log1p(df['revenue'].fillna(0).clip(lower=0))
df['has_budget']      = (df['budget'].fillna(0) > 0).astype(int)
df['has_revenue']     = (df['revenue'].fillna(0) > 0).astype(int)
df['log_popularity']  = np.log1p(df['popularity'].fillna(0).clip(lower=0))
df['is_english']      = (df['original_language'] == 'en').astype(int)
df['is_french']       = (df['original_language'] == 'fr').astype(int)
df['is_japanese']     = (df['original_language'] == 'ja').astype(int)
df['is_korean']       = (df['original_language'] == 'ko').astype(int)
df['is_spanish']      = (df['original_language'] == 'es').astype(int)
df['is_hindi']        = (df['original_language'] == 'hi').astype(int)
df['release_date']    = pd.to_datetime(df['release_date'], errors='coerce')
df['release_month']   = df['release_date'].dt.month.fillna(0).astype(int)
df['is_oscar_season'] = df['release_month'].isin([10,11,12]).astype(int)
df['is_summer']       = df['release_month'].isin([6,7,8]).astype(int)
df['has_homepage']    = df['homepage'].notna().astype(int)
df['has_tagline']     = df['tagline'].notna().astype(int)
df['overview_len']    = df['overview'].fillna('').apply(len)
df['n_spoken_langs']  = df['spoken_languages'].fillna('').apply(
    lambda x: len([e for e in str(x).split(',') if e.strip()]))
df['n_companies']     = df['production_companies'].fillna('').apply(
    lambda x: len([e for e in str(x).split(',') if e.strip()]))
df['n_countries']     = df['production_countries'].fillna('').apply(
    lambda x: len([e for e in str(x).split(',') if e.strip()]))
df['n_keywords']      = df['keywords'].fillna('').apply(
    lambda x: len([e for e in str(x).split(',') if e.strip()]))
df['log_num_votes']   = np.log1p(df['num_votes'].fillna(0))

TMDB_STATIC = ['log_budget','log_revenue','has_budget','has_revenue','log_popularity',
               'is_english','is_french','is_japanese','is_korean','is_spanish','is_hindi',
               'release_month','is_oscar_season','is_summer','has_homepage','has_tagline',
               'overview_len','n_spoken_langs','n_companies','n_countries','n_keywords',
                              ]

GRAPH_STATIC = [c for c in [
    'community_avg_rating','community_std_rating','n_cast','n_distinct_comms',
    'community_entropy','cast_deg_mean','cast_deg_max','cast_pr_mean','cast_pr_max',
    'cast_bc_mean','cast_bc_max',
    'genre_drama','genre_comedy','genre_action','genre_crime','genre_romance',
    'genre_thriller','genre_adventure','genre_horror','genre_mystery','genre_fantasy',
    'genre_biography','genre_sci_fi','genre_animation','genre_family','genre_history',
    'start_year','runtime_minutes'] if c in df.columns]

ALL_STATIC = GRAPH_STATIC + TMDB_STATIC
df[ALL_STATIC] = df[ALL_STATIC].fillna(df[ALL_STATIC].median()).fillna(0)

movie_comm  = {}
movie_homog = {}
for _, row in crew_df.iterrows():
    tc      = row['tconst']
    persons = []
    for col in ['directors', 'writers']:
        val = row[col]
        if pd.notna(val) and val not in ['\\N', 'nan']:
            persons += [p.strip() for p in str(val).split(',') if p.strip()]
    comms = [assignments[p] for p in persons if p in assignments]
    if comms:
        top_c, top_n = Counter(comms).most_common(1)[0]
        movie_comm[tc]  = top_c
        movie_homog[tc] = top_n / len(comms)

df['lou_homogeneity'] = df['movie_id'].map(movie_homog).fillna(0)
df['lou_n_persons']   = df['movie_id'].map(movie_comm).map(comm_sizes).fillna(0)
df['lou_is_major']    = (df['lou_n_persons'] >= 100).astype(float)
LOU_STATIC = ['lou_homogeneity', 'lou_n_persons', 'lou_is_major']

crew_map_dir = defaultdict(list)
crew_map_wri = defaultdict(list)

for _, row in crew_df.iterrows():
    tc = row['tconst']
    if tc not in graph_films:
        continue
    dirs = [p.strip() for p in str(row['directors']).split(',')
            if p.strip() and str(row['directors']) not in ['nan','\\N']]
    wris = [p.strip() for p in str(row['writers']).split(',')
            if p.strip() and str(row['writers']) not in ['nan','\\N']]
    crew_map_dir[tc] = dirs
    crew_map_wri[tc] = wris

print("  Carregando atores do grafo limpo...")
with open(f'{BASE}/grafo_limpo.graphml', encoding='utf-8') as f:
    raw_graphml = f.read()

_node_map = {}
for m in re.finditer(r'<node id="(n\d+)"[^>]*>.*?<data key="id">([^<]+)</data>',
                     raw_graphml, re.DOTALL):
    _node_map[m.group(1)] = m.group(2)

crew_map_act = defaultdict(list)
for m in re.finditer(
        r'<edge[^>]+source="(n\d+)" target="(n\d+)" label="ATUOU_EM"', raw_graphml):
    pid = _node_map.get(m.group(1), '')
    fid = _node_map.get(m.group(2), '')
    if pid.startswith('nm') and fid in graph_films and pid in assignments:
        crew_map_act[fid].append(pid)

crew_map_all = defaultdict(list)
for tc in set(list(crew_map_dir) + list(crew_map_wri) + list(crew_map_act)):
    crew_map_all[tc] = list(set(
        crew_map_dir.get(tc, []) +
        crew_map_wri.get(tc, []) +
        crew_map_act.get(tc, [])))

print(f"  Filmes com atores: {sum(1 for v in crew_map_act.values() if v):,}"
                                                                                )

ENTITY_COLS = ['production_companies', 'production_countries', 'genres', 'keywords']
film_entity_map = {row['movie_id']: {c: row[c] for c in ENTITY_COLS}
                   for _, row in df.iterrows()}

X_static = df[ALL_STATIC + LOU_STATIC].values.astype(np.float32)
film_ids = df['movie_id'].values

def build_person_stores(idxs):
    d_dir = defaultdict(list)
    d_wri = defaultdict(list)
    d_act = defaultdict(list)
    d_all = defaultdict(list)
    for i in idxs:
        tc = film_ids[i]; r = y_full[i]
        for p in crew_map_dir.get(tc, []): d_dir[p].append((tc, r))
        for p in crew_map_wri.get(tc, []): d_wri[p].append((tc, r))
        for p in crew_map_act.get(tc, []): d_act[p].append((tc, r))
        for p in crew_map_all.get(tc, []): d_all[p].append((tc, r))
    return d_dir, d_wri, d_act, d_all

def loo_smooth(pid, fid, store):
    others = [r for f2, r in store.get(pid, []) if f2 != fid]
    c = len(others)
    return (sum(others) + K_SMOOTH * GLOBAL_AVG) / (c + K_SMOOTH) if c else GLOBAL_AVG

def compute_role_stats(vals, d_role, tc, crew_map_r):
    GA = GLOBAL_AVG
    if not vals:
        return np.array([GA, GA, 0., 0., GA, GA], dtype=np.float32)
    avg    = float(np.mean(vals))
    mx     = float(max(vals))
    std    = float(np.std(vals)) if len(vals) > 1 else 0.
    n_high = float(sum(1 for v in vals if v >= 7.0))
    top3   = float(np.mean(sorted(vals, reverse=True)[:3]))
    ws     = [len(d_role.get(p, [])) for p in crew_map_r.get(tc, []) if p in d_role]
    w_avg  = float(np.average(vals, weights=ws)) if ws and len(ws)==len(vals) else avg
    return np.array([avg, mx, std, n_high, top3, w_avg], dtype=np.float32)

def film_loo_features(tc, d_dir, d_wri, d_act, d_all):
    dir_vals = [loo_smooth(p, tc, d_dir) for p in crew_map_dir.get(tc, []) if p in d_dir]
    wri_vals = [loo_smooth(p, tc, d_wri) for p in crew_map_wri.get(tc, []) if p in d_wri]
    act_vals = [loo_smooth(p, tc, d_act) for p in crew_map_act.get(tc, []) if p in d_act]
    all_vals = [loo_smooth(p, tc, d_all) for p in crew_map_all.get(tc, []) if p in d_all]
    return np.concatenate([
        compute_role_stats(dir_vals, d_dir, tc, crew_map_dir),
        compute_role_stats(wri_vals, d_wri, tc, crew_map_wri),
        compute_role_stats(act_vals, d_act, tc, crew_map_act),
        compute_role_stats(all_vals, d_all, tc, crew_map_all),
    ])

def build_entity_stats(idxs, col):
    stats = {}
    for i in idxs:
        val = film_entity_map[film_ids[i]].get(col)
        r   = y_full[i]
        if pd.isna(val) or str(val).strip() in ['', 'nan']:
            continue
        for e in str(val).split(','):
            e = e.strip()
            if not e:
                continue
            if e not in stats:
                stats[e] = [0., 0]
            stats[e][0] += r
            stats[e][1] += 1
    return stats

def entity_loo_features(tc, r_film, stats_co, stats_ct, stats_gen, stats_kw, is_train):
    results = []
    ent = film_entity_map.get(tc, {})
    for col_key, stats in [('production_companies', stats_co),
                            ('production_countries', stats_ct),
                            ('genres',              stats_gen),
                            ('keywords',            stats_kw)]:
        val_str = ent.get(col_key)
        if pd.isna(val_str) or str(val_str).strip() in ['', 'nan']:
            results += [GLOBAL_AVG, GLOBAL_AVG]
            continue
        vals = []
        for e in str(val_str).split(','):
            e = e.strip()
            if not e or e not in stats:
                continue
            s, c = stats[e]
            if is_train:
                s -= r_film
                c -= 1
            vals.append((s + K_SMOOTH * GLOBAL_AVG) / (c + K_SMOOTH) if c > 0 else GLOBAL_AVG)
        results += ([float(np.mean(vals)), float(max(vals))]
                    if vals else [GLOBAL_AVG, GLOBAL_AVG])
    return np.array(results, dtype=np.float32)

def build_comm_ratings(idxs):
    crd = defaultdict(list)
    for i in idxs:
        tc  = film_ids[i]
        cid = movie_comm.get(tc)
        if cid is not None:
            crd[cid].append((tc, y_full[i]))
    return crd

def lou_comm_loo(tc, r_film, comm_ratings):
    cid = movie_comm.get(tc)
    if cid is None:
        return np.array([GLOBAL_AVG], dtype=np.float32)
    others = [r for f2, r in comm_ratings.get(cid, []) if f2 != tc]
    c = len(others)
    return np.array([(sum(others) + K_SMOOTH * GLOBAL_AVG) / (c + K_SMOOTH)
                     if c else GLOBAL_AVG], dtype=np.float32)

def build_X(idxs, f_dir, f_wri, f_act, f_all,
            f_co, f_ct, f_gen, f_kw, f_comm, is_train):
    rows = []
    for i in idxs:
        tc = film_ids[i]
        r  = y_full[i]
        rows.append(np.concatenate([
            X_static[i],
            film_loo_features(tc, f_dir, f_wri, f_act, f_all),
            entity_loo_features(tc, r, f_co, f_ct, f_gen, f_kw, is_train=is_train),
            lou_comm_loo(tc, r, f_comm),
        ]))
    return np.nan_to_num(np.array(rows, dtype=np.float32), nan=0., posinf=0., neginf=0.)

ALPHAS = np.logspace(-2, 4, 60)
kf     = KFold(n_splits=5, shuffle=True, random_state=42)

def run_ridge(leak_mode):
    print(f"\n{'='*70}")
    print(f"[{leak_mode} DATA LEAK]")
    print(f"{'='*70}")

    oof         = np.zeros(n)
    best_alphas = []

    if leak_mode == 'COM':
        all_idxs = np.arange(n)
        g_dir, g_wri, g_act, g_all = build_person_stores(all_idxs)
        g_co   = build_entity_stats(all_idxs, 'production_companies')
        g_ct   = build_entity_stats(all_idxs, 'production_countries')
        g_gen  = build_entity_stats(all_idxs, 'genres')
        g_kw   = build_entity_stats(all_idxs, 'keywords')
        g_comm = build_comm_ratings(all_idxs)

    for fold, (tr, val) in enumerate(kf.split(np.arange(n))):
        if leak_mode == 'SEM':
            f_dir, f_wri, f_act, f_all = build_person_stores(tr)
            f_co   = build_entity_stats(tr, 'production_companies')
            f_ct   = build_entity_stats(tr, 'production_countries')
            f_gen  = build_entity_stats(tr, 'genres')
            f_kw   = build_entity_stats(tr, 'keywords')
            f_comm = build_comm_ratings(tr)
        else:
            f_dir, f_wri, f_act, f_all = g_dir, g_wri, g_act, g_all
            f_co, f_ct, f_gen, f_kw    = g_co, g_ct, g_gen, g_kw
            f_comm                     = g_comm

        val_in_stats = (leak_mode == 'COM')

        X_tr  = build_X(tr,  f_dir, f_wri, f_act, f_all,
                         f_co, f_ct, f_gen, f_kw, f_comm, is_train=True)
        X_val = build_X(val, f_dir, f_wri, f_act, f_all,
                         f_co, f_ct, f_gen, f_kw, f_comm, is_train=val_in_stats)

        if fold == 0:
            print(f"  Features totais: {X_tr.shape[1]}")

        sc    = StandardScaler()
        X_tr  = sc.fit_transform(X_tr)
        X_val = sc.transform(X_val)

        model = RidgeCV(alphas=ALPHAS, cv=5)
        model.fit(X_tr, y_full[tr])
        oof[val]    = model.predict(X_val)
        best_alphas.append(model.alpha_)

        r2f = r2_score(y_full[val], oof[val])
        print(f"  Fold {fold+1}/5  alpha={model.alpha_:.3f}  val R²={r2f:.4f}")

    r2   = r2_score(y_full, oof)
    rmse = np.sqrt(mean_squared_error(y_full, oof))
    print(f"\n  OOF R²={r2:.4f}  RMSE={rmse:.4f}")
    print(f"  Alphas por fold: {[round(a, 2) for a in best_alphas]}")
    return r2, rmse, oof

r2_leak,  rmse_leak,  oof_leak  = run_ridge('COM')
r2_clean, rmse_clean, oof_clean = run_ridge('SEM')

print(f"\n{'='*70}")
print(f"  RESUMO")
print(f"  {'Modelo':<40} {'R2':>7}  {'RMSE':>7}  {'Leak':>5}")
print(f"  {'-'*60}")
print(f"  {'Ridge LOO (com leak)':<40} {r2_leak:>7.4f}  {rmse_leak:>7.4f}  {'SIM':>5}")
print(f"  {'Ridge LOO (sem leak)':<40} {r2_clean:>7.4f}  {rmse_clean:>7.4f}  {'NAO':>5}")
print(f"  {'-'*60}")
print(f"  Delta R2 (leak - clean): {r2_leak - r2_clean:+.4f}")
print(f"{'='*70}")
print(f"\n  Tempo total: {time.time() - t0:.1f}s")

out = df[['movie_id', 'title', 'rating']].copy()
out['oof_ridge_com_leak'] = oof_leak
out['oof_ridge_sem_leak'] = oof_clean
out.to_csv(f'{BASE}/ridge_ensemble_predicoes.csv', index=False)

with open(f'{BASE}/ridge_ensemble_resultados.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['modelo', 'R2', 'RMSE', 'data_leak'])
    w.writeheader()
    w.writerow({'modelo': 'Ridge LOO (com leak)', 'R2': round(r2_leak, 4), 'RMSE': round(rmse_leak, 4), 'data_leak': 'Sim'})
    w.writerow({'modelo': 'Ridge LOO (sem leak)', 'R2': round(r2_clean, 4), 'RMSE': round(rmse_clean, 4), 'data_leak': 'Nao'})

print("Salvo: ridge_ensemble_predicoes.csv | ridge_ensemble_resultados.csv")

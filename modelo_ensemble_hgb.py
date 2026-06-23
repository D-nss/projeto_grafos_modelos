import os, re, json, warnings, csv, time
import pandas as pd
import numpy as np
from collections import Counter, defaultdict
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error
warnings.filterwarnings('ignore')

t0   = time.time()
BASE = os.path.dirname(os.path.abspath(__file__))
GLOBAL_AVG = 6.2
K_SMOOTH   = 10

print("=" * 65)
print("MODELO 3b — Ensemble HGB_main + HGB_deep (sem Ridge)")
print("  Comparação: COM data leak  vs  SEM data leak")
print("=" * 65)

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
print(f"  Filmes: {n:,}")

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

GRAPH_STATIC = [
    'community_avg_rating','community_std_rating','n_cast','n_distinct_comms',
    'community_entropy','cast_deg_mean','cast_deg_max','cast_pr_mean','cast_pr_max',
    'cast_bc_mean','cast_bc_max',
    'genre_drama','genre_comedy','genre_action','genre_crime','genre_romance',
    'genre_thriller','genre_adventure','genre_horror','genre_mystery','genre_fantasy',
    'genre_biography','genre_sci_fi','genre_animation','genre_family','genre_history',
    'start_year','runtime_minutes',
]
GRAPH_STATIC = [c for c in GRAPH_STATIC if c in df.columns]
ALL_STATIC = GRAPH_STATIC + TMDB_STATIC
df[ALL_STATIC] = df[ALL_STATIC].fillna(df[ALL_STATIC].median()).fillna(0)

movie_comm = {}; movie_homog = {}
for _, row in crew_df.iterrows():
    tc = row['tconst']
    persons = []
    for col in ['directors', 'writers']:
        val = row[col]
        if pd.notna(val) and val not in ['\\N', 'nan']:
            persons += [p.strip() for p in str(val).split(',') if p.strip()]
    comms = [assignments[p] for p in persons if p in assignments]
    if comms:
        top_c, top_n = Counter(comms).most_common(1)[0]
        movie_comm[tc] = top_c; movie_homog[tc] = top_n / len(comms)

df['lou_homogeneity'] = df['movie_id'].map(movie_homog).fillna(0)
df['lou_n_persons']   = df['movie_id'].map(movie_comm).map(comm_sizes).fillna(0)
df['lou_is_major']    = (df['lou_n_persons'] >= 100).astype(float)
LOU_STATIC = ['lou_homogeneity', 'lou_n_persons', 'lou_is_major']

crew_map_dir = defaultdict(list); crew_map_wri = defaultdict(list)
for _, row in crew_df.iterrows():
    tc = row['tconst']
    if tc not in graph_films: continue
    dirs = [p.strip() for p in str(row['directors']).split(',')
            if p.strip() and str(row['directors']) not in ['nan','\\N']]
    wris = [p.strip() for p in str(row['writers']).split(',')
            if p.strip() and str(row['writers']) not in ['nan','\\N']]
    crew_map_dir[tc] = dirs; crew_map_wri[tc] = wris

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
    pid = _node_map.get(m.group(1), ''); fid = _node_map.get(m.group(2), '')
    if pid.startswith('nm') and fid in graph_films and pid in assignments:
        crew_map_act[fid].append(pid)

crew_map_all = defaultdict(list)
for tc in set(list(crew_map_dir) + list(crew_map_wri) + list(crew_map_act)):
    crew_map_all[tc] = list(set(
        crew_map_dir.get(tc,[]) + crew_map_wri.get(tc,[]) + crew_map_act.get(tc,[])))

ENTITY_COLS = ['production_companies', 'production_countries', 'genres', 'keywords']
film_entity_map = {row['movie_id']: {c: row[c] for c in ENTITY_COLS}
                   for _, row in df.iterrows()}

X_static = df[ALL_STATIC + LOU_STATIC].values.astype(np.float32)
film_ids = df['movie_id'].values

def build_person_stores(idxs):
    d_dir = defaultdict(list); d_wri = defaultdict(list)
    d_act = defaultdict(list); d_all = defaultdict(list)
    for i in idxs:
        tc = film_ids[i]; r = y_full[i]
        for p in crew_map_dir.get(tc,[]): d_dir[p].append((tc,r))
        for p in crew_map_wri.get(tc,[]): d_wri[p].append((tc,r))
        for p in crew_map_act.get(tc,[]): d_act[p].append((tc,r))
        for p in crew_map_all.get(tc,[]): d_all[p].append((tc,r))
    return d_dir, d_wri, d_act, d_all

def loo_smooth(pid, fid, store):
    others = [r for f2, r in store.get(pid,[]) if f2 != fid]
    c = len(others)
    return (sum(others) + K_SMOOTH * GLOBAL_AVG) / (c + K_SMOOTH) if c else GLOBAL_AVG

def compute_role_stats(vals, d_role, tc, crew_map_r):
    GA = GLOBAL_AVG
    if not vals:
        return np.array([GA, GA, 0., 0., GA, GA], dtype=np.float32)
    ws = [len(d_role.get(p,[])) for p in crew_map_r.get(tc,[]) if p in d_role]
    return np.array([
        float(np.mean(vals)), float(max(vals)),
        float(np.std(vals)) if len(vals) > 1 else 0.,
        float(sum(1 for v in vals if v >= 7.0)),
        float(np.mean(sorted(vals, reverse=True)[:3])),
        float(np.average(vals, weights=ws)) if ws and len(ws)==len(vals) else float(np.mean(vals)),
    ], dtype=np.float32)

def film_loo_features(tc, d_dir, d_wri, d_act, d_all):
    dir_vals = [loo_smooth(p,tc,d_dir) for p in crew_map_dir.get(tc,[]) if p in d_dir]
    wri_vals = [loo_smooth(p,tc,d_wri) for p in crew_map_wri.get(tc,[]) if p in d_wri]
    act_vals = [loo_smooth(p,tc,d_act) for p in crew_map_act.get(tc,[]) if p in d_act]
    all_vals = [loo_smooth(p,tc,d_all) for p in crew_map_all.get(tc,[]) if p in d_all]
    return np.concatenate([
        compute_role_stats(dir_vals, d_dir, tc, crew_map_dir),
        compute_role_stats(wri_vals, d_wri, tc, crew_map_wri),
        compute_role_stats(act_vals, d_act, tc, crew_map_act),
        compute_role_stats(all_vals, d_all, tc, crew_map_all),
    ])

def build_entity_stats(idxs, col):
    stats = defaultdict(lambda: [0., 0])
    for i in idxs:
        val = film_entity_map[film_ids[i]].get(col); r = y_full[i]
        if pd.isna(val) or str(val).strip() in ['','nan']: continue
        for e in str(val).split(','):
            e = e.strip()
            if e: stats[e][0] += r; stats[e][1] += 1
    return stats

def entity_loo_features(tc, r_film, s_co, s_ct, s_gen, s_kw, is_train=True):
    results = []
    entity_data = film_entity_map.get(tc, {})
    for col_key, stats in [('production_companies',s_co),('production_countries',s_ct),
                            ('genres',s_gen),('keywords',s_kw)]:
        val_str = entity_data.get(col_key)
        if pd.isna(val_str) or str(val_str).strip() in ['','nan']:
            results += [GLOBAL_AVG, GLOBAL_AVG]; continue
        vals = []
        for e in str(val_str).split(','):
            e = e.strip()
            if not e or e not in stats: continue
            s, c = stats[e]
            if is_train: s -= r_film; c -= 1
            vals.append((s + K_SMOOTH*GLOBAL_AVG)/(c+K_SMOOTH) if c > 0 else GLOBAL_AVG)
        results += ([np.mean(vals), max(vals)] if vals else [GLOBAL_AVG, GLOBAL_AVG])
    return np.array(results, dtype=np.float32)

def build_comm_ratings(idxs):
    crd = defaultdict(list)
    for i in idxs:
        tc = film_ids[i]; cid = movie_comm.get(tc)
        if cid is not None: crd[cid].append((tc, y_full[i]))
    return crd

def lou_comm_loo(tc, r_film, comm_ratings):
    cid = movie_comm.get(tc)
    if cid is None: return np.array([GLOBAL_AVG], dtype=np.float32)
    others = [r for f2, r in comm_ratings.get(cid,[]) if f2 != tc]
    c = len(others)
    return np.array([(sum(others)+K_SMOOTH*GLOBAL_AVG)/(c+K_SMOOTH) if c else GLOBAL_AVG],
                    dtype=np.float32)

HGB_MAIN = dict(max_iter=500, learning_rate=0.03, max_depth=6,
                min_samples_leaf=15, l2_regularization=0.1, random_state=42)
HGB_DEEP = dict(max_iter=400, learning_rate=0.05, max_depth=8,
                min_samples_leaf=10, l2_regularization=0.05, random_state=42)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

def run(leak_mode):
    print(f"\n{'='*65}")
    print(f"[{leak_mode} DATA LEAK]")
    print(f"{'='*65}")

    oof_main = np.zeros(n); oof_deep = np.zeros(n)

    if leak_mode == 'COM':
        all_idxs = np.arange(n)
        g_dir, g_wri, g_act, g_all = build_person_stores(all_idxs)
        g_co  = build_entity_stats(all_idxs, 'production_companies')
        g_ct  = build_entity_stats(all_idxs, 'production_countries')
        g_gen = build_entity_stats(all_idxs, 'genres')
        g_kw  = build_entity_stats(all_idxs, 'keywords')
        g_comm = build_comm_ratings(all_idxs)

    val_in_stats = (leak_mode == 'COM')

    for fold, (tr, val) in enumerate(kf.split(np.arange(n))):
        if leak_mode == 'SEM':
            f_dir, f_wri, f_act, f_all = build_person_stores(tr)
            f_co  = build_entity_stats(tr, 'production_companies')
            f_ct  = build_entity_stats(tr, 'production_countries')
            f_gen = build_entity_stats(tr, 'genres')
            f_kw  = build_entity_stats(tr, 'keywords')
            f_comm = build_comm_ratings(tr)
        else:
            f_dir, f_wri, f_act, f_all = g_dir, g_wri, g_act, g_all
            f_co, f_ct, f_gen, f_kw = g_co, g_ct, g_gen, g_kw
            f_comm = g_comm

        def build_X(idxs, is_train=True):
            rows = []
            for i in idxs:
                tc = film_ids[i]; r = y_full[i]
                rows.append(np.concatenate([
                    X_static[i],
                    film_loo_features(tc, f_dir, f_wri, f_act, f_all),
                    entity_loo_features(tc, r, f_co, f_ct, f_gen, f_kw, is_train=is_train),
                    lou_comm_loo(tc, r, f_comm),
                ]))
            return np.nan_to_num(np.array(rows, dtype=np.float32), nan=0., posinf=0., neginf=0.)

        X_tr  = build_X(tr, is_train=True)
        X_val = build_X(val, is_train=val_in_stats)

        m1 = HistGradientBoostingRegressor(**HGB_MAIN)
        m1.fit(X_tr, y_full[tr]); oof_main[val] = m1.predict(X_val)

        m2 = HistGradientBoostingRegressor(**HGB_DEEP)
        m2.fit(X_tr, y_full[tr]); oof_deep[val] = m2.predict(X_val)

        r2f = r2_score(y_full[val], (oof_main[val] + oof_deep[val]) / 2)
        print(f"  Fold {fold+1}/5  R²(avg)={r2f:.4f}")

    r2_main  = r2_score(y_full, oof_main)
    r2_deep  = r2_score(y_full, oof_deep)
    rmse_main  = np.sqrt(mean_squared_error(y_full, oof_main))
    rmse_deep  = np.sqrt(mean_squared_error(y_full, oof_deep))

    best_r2, best_w = -np.inf, (0.5, 0.5)
    for w1 in np.linspace(0.0, 1.0, 21):
        w2 = round(1.0 - w1, 4)
        ens = w1 * oof_main + w2 * oof_deep
        r2  = r2_score(y_full, ens)
        if r2 > best_r2:
            best_r2, best_w = r2, (round(w1, 2), round(w2, 2))

    w1, w2 = best_w
    ens      = w1 * oof_main + w2 * oof_deep
    r2_ens   = r2_score(y_full, ens)
    rmse_ens = np.sqrt(mean_squared_error(y_full, ens))

    print(f"\n  Modelos individuais:")
    print(f"    {'HGB_main':<12} R²={r2_main:.4f}  RMSE={rmse_main:.4f}")
    print(f"    {'HGB_deep':<12} R²={r2_deep:.4f}  RMSE={rmse_deep:.4f}")
    print(f"\n  Pesos ótimos: HGB_main={w1:.0%}  HGB_deep={w2:.0%}")
    print(f"  Ensemble      R²={r2_ens:.4f}  RMSE={rmse_ens:.4f}")
    print(f"  Ganho vs melhor individual: ΔR²={r2_ens - max(r2_main, r2_deep):+.4f}")

    return r2_ens, rmse_ens, ens, r2_main, r2_deep, w1, w2

r2_leak,  rmse_leak,  ens_leak,  r2ml, r2dl, w1l, w2l = run('COM')
r2_clean, rmse_clean, ens_clean, r2mc, r2dc, w1c, w2c = run('SEM')

print(f"\n{'='*65}")
print(f"  {'Modelo':<30} {'R²':>7}  {'RMSE':>7}  {'Leak':>6}")
print(f"  {'-'*55}")
for label, r2_m, r2_d, r2_e, rmse_e, w1, w2, leak in [
    ('COM leak', r2ml, r2dl, r2_leak,  rmse_leak,  w1l, w2l, 'SIM'),
    ('SEM leak', r2mc, r2dc, r2_clean, rmse_clean, w1c, w2c, 'NÃO'),
]:
    print(f"  {'─'*55}")
    print(f"  Modo: {label}")
    print(f"    {'HGB_main':<28} {r2_m:>7.4f}         peso={w1:.0%}")
    print(f"    {'HGB_deep':<28} {r2_d:>7.4f}         peso={w2:.0%}")
    print(f"    {'Ensemble final':<28} {r2_e:>7.4f}  {rmse_e:>7.4f}  {leak:>6}")
print(f"  {'─'*55}")
print(f"  ΔR² ensemble (leak - clean): {r2_leak - r2_clean:+.4f}")
print(f"{'='*65}")
print(f"\n  Tempo total: {time.time()-t0:.1f}s")

out = df[['movie_id','title','rating']].copy()
out['oof_hgb_ens_com_leak'] = ens_leak
out['oof_hgb_ens_sem_leak'] = ens_clean
out.to_csv(f'{BASE}/ensemble_hgb_predicoes.csv', index=False)

with open(f'{BASE}/ensemble_hgb_resultados.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['modelo','R2','RMSE','data_leak'])
    w.writeheader()
    w.writerow({'modelo':'Ensemble HGB (com leak)', 'R2':round(r2_leak,4), 'RMSE':round(rmse_leak,4), 'data_leak':'Sim'})
    w.writerow({'modelo':'Ensemble HGB (sem leak)', 'R2':round(r2_clean,4), 'RMSE':round(rmse_clean,4), 'data_leak':'Não'})

print("Salvo: ensemble_hgb_predicoes.csv | ensemble_hgb_resultados.csv")

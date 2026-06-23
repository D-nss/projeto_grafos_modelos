import os, re, json, warnings
import csv
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import HeteroData
warnings.filterwarnings('ignore')

BASE       = os.path.dirname(os.path.abspath(__file__))
GLOBAL_AVG = 6.2
K_FOLD     = 10
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
print("=" * 70)
print("ETAPA 15 — GAT Melhorado (features ricas + 4 camadas + calibração)")
print(f"  Device: {DEVICE}")
print("=" * 70)

t0 = __import__('time').time()

print("\n[1/7] Carregando dados...")

df_base = pd.read_csv(f'{BASE}/etapa3_dataset.csv')
crew_df = pd.read_csv(f'{BASE}/imdb_crew_features.csv')
basics  = pd.read_csv(f'{BASE}/imdb_basics_features.csv')
ratings = pd.read_csv(f'{BASE}/imdb_ratings_features.csv')

with open(f'{BASE}/louvain_clean_result.json') as f:
    lou = json.load(f)
assignments = lou['assignments']
comm_sizes  = Counter(assignments.values())

df = df_base.merge(basics, on='movie_id', how='left')
df = df.merge(ratings, on='movie_id', how='left')
df = df.dropna(subset=['rating']).reset_index(drop=True)
graph_ids = set(df['movie_id'].values)
print(f"  Filmes: {len(df):,}")

print("[2/7] Carregando features etapa6 para nós de filme...")

e6_all = pd.read_csv(f'{BASE}/etapa6_dataset_enriquecido.csv')
EXCLUIR_E6 = {'rating','title','community_id','imdb_id_num','year_proxy','tconst_norm','log_tconst'}

e6_num_cols_all = []
for c in e6_all.columns:
    if c == 'movie_id' or c in EXCLUIR_E6: continue
    if pd.api.types.is_numeric_dtype(e6_all[c]):
        e6_num_cols_all.append(c)

existing_df_cols = set(df.columns)
e6_new_cols   = [c for c in e6_num_cols_all if c not in existing_df_cols]
e6_exist_cols = [c for c in e6_num_cols_all if c in existing_df_cols]

e6_feat = e6_all[['movie_id'] + e6_new_cols].copy()
for c in e6_new_cols:
    e6_feat[c] = pd.to_numeric(e6_feat[c], errors='coerce')

df = df.merge(e6_feat, on='movie_id', how='left')
e6_num_cols = e6_exist_cols + e6_new_cols

df[e6_num_cols] = df[e6_num_cols].fillna(df[e6_num_cols].median())
df[e6_num_cols] = df[e6_num_cols].fillna(0.0)
print(f"  Features de filme: {len(e6_num_cols)}")

print("[3/7] Construindo features de pessoa + prior IMDb...")

imdb_ext = {}
with open(f'{BASE}/title.ratings.tsv') as f:
    for row in csv.DictReader(f, delimiter='\t'):
        tc = row['tconst']
        if tc not in graph_ids and int(row['numVotes']) >= 10:
            imdb_ext[tc] = float(row['averageRating'])

prior_sum = defaultdict(float); prior_cnt = defaultdict(int)
with open(f'{BASE}/title.crew.tsv') as f:
    for row in csv.DictReader(f, delimiter='\t'):
        if row['tconst'] not in imdb_ext: continue
        r_v = imdb_ext[row['tconst']]
        for col in ['directors','writers']:
            for p in row[col].split(','):
                p = p.strip()
                if p and p != '\\N':
                    prior_sum[p] += r_v; prior_cnt[p] += 1

def adaptive_k(n): return max(1., 15./(1.+np.log1p(n)))
def get_prior(pid):
    n = prior_cnt.get(pid, 0)
    if n == 0: return GLOBAL_AVG, 0
    k = adaptive_k(n)
    return (prior_sum[pid] + k*GLOBAL_AVG)/(n+k), n

crew_map_dir = defaultdict(list); crew_map_wri = defaultdict(list)
for _, row in crew_df.iterrows():
    tc = row['tconst']
    dirs = [p.strip() for p in str(row['directors']).split(',')
            if p.strip() and str(row['directors']) not in ['nan','\\N']]
    wris = [p.strip() for p in str(row['writers']).split(',')
            if p.strip() and str(row['writers']) not in ['nan','\\N']]
    crew_map_dir[tc]=dirs; crew_map_wri[tc]=wris

with open(f'{BASE}/grafo_limpo.graphml', encoding='utf-8') as f:
    raw = f.read()

node_id_to_imdb = {}
for m in re.finditer(r'<node id="(n\d+)" labels=":(\w+)">.*?<data key="id">([^<]+)</data>', raw):
    node_id_to_imdb[m.group(1)] = m.group(3)

person_films = defaultdict(list)
film_persons = defaultdict(list)
edge_types   = {}

for m in re.finditer(r'<edge[^>]+source="(n\d+)" target="(n\d+)" label="([^"]+)"', raw):
    pid = node_id_to_imdb.get(m.group(1),'')
    fid = node_id_to_imdb.get(m.group(2),'')
    lbl = m.group(3)
    if pid.startswith('nm') and fid in graph_ids:
        person_films[pid].append(fid)
        film_persons[fid].append((pid, lbl))
        edge_types[(pid,fid)] = lbl

all_persons = sorted(set(pid for pid in person_films if person_films[pid] and pid in assignments))
person_idx  = {p: i for i, p in enumerate(all_persons)}
film_idx    = {f: i for i, f in enumerate(df['movie_id'])}

crew_map_act = defaultdict(list)
for (pid, fid), lbl in edge_types.items():
    if lbl == 'ATUOU_EM' and pid in assignments:
        crew_map_act[fid].append(pid)

crew_map_all = defaultdict(list)
for tc in set(list(crew_map_dir) + list(crew_map_wri) + list(crew_map_act)):
    crew_map_all[tc] = list(set(
        crew_map_dir.get(tc, []) +
        crew_map_wri.get(tc, []) +
        crew_map_act.get(tc, [])
    ))

print(f"  Pessoas: {len(all_persons):,}  |  Filmes: {len(film_idx):,}")
print(f"  Atores no grafo limpo: {sum(len(v) for v in crew_map_act.values()):,} arestas")

movie_comm = {}; movie_homog = {}
for _, row in crew_df.iterrows():
    tc = row['tconst']
    persons = crew_map_all[tc]
    comms = [assignments[p] for p in persons if p in assignments]
    if comms:
        top_c, top_n = Counter(comms).most_common(1)[0]
        movie_comm[tc]=top_c; movie_homog[tc]=top_n/len(comms)

print("[4/7] Construindo features de pessoa...")

person_deg = defaultdict(int); film_deg = defaultdict(int)
for pid in all_persons:
    person_deg[pid] = len(person_films[pid])
    for fid in person_films[pid]:
        film_deg[fid] += 1

pr_map = defaultdict(float); bc_map = defaultdict(float)
try:
    node_df = pd.read_csv(f'{BASE}/node_features.csv')
    for _, row in node_df.iterrows():
        pid = str(row.get('node_id',''))
        if pid.startswith('nm'):
            pr_map[pid] = float(row.get('pagerank',0))
            bc_map[pid] = float(row.get('betweenness',0))
    print("  Usando pagerank/betweenness pre-computados.")
except Exception:
    print("  node_features.csv não encontrado — usando grau como proxy.")

p_deg_arr  = np.array([person_deg[p] for p in all_persons], dtype=np.float32)
p_pr_arr   = np.array([pr_map[p] for p in all_persons], dtype=np.float32)
p_bc_arr   = np.array([bc_map[p] for p in all_persons], dtype=np.float32)
p_prior    = np.array([get_prior(p)[0] for p in all_persons], dtype=np.float32)
p_n_imdb   = np.array([prior_cnt.get(p,0) for p in all_persons], dtype=np.float32)
p_comm_sz  = np.array([comm_sizes.get(assignments.get(p,''),1) for p in all_persons], dtype=np.float32)

is_dir  = np.array([any(p in crew_map_dir.get(f,[]) for f in person_films[p]) for p in all_persons], dtype=np.float32)
is_wri  = np.array([any(p in crew_map_wri.get(f,[]) for f in person_films[p]) for p in all_persons], dtype=np.float32)
is_act  = np.array([int(not is_dir[i] and not is_wri[i]) for i,_ in enumerate(all_persons)], dtype=np.float32)

def norm01(a): mn=a.min(); mx=a.max(); return (a-mn)/(mx-mn+1e-8)
k_adapt = np.array([adaptive_k(n) for n in p_n_imdb], dtype=np.float32)

person_feats = np.stack([
    norm01(p_prior),
    norm01(p_n_imdb),
    norm01(p_deg_arr),
    norm01(p_pr_arr if p_pr_arr.max()>0 else p_deg_arr),
    norm01(p_bc_arr if p_bc_arr.max()>0 else p_deg_arr),
    norm01(p_comm_sz),
    is_dir, is_wri, is_act,
    norm01(k_adapt),
], axis=1).astype(np.float32)
print(f"  Features de pessoa: {person_feats.shape[1]}")

film_feat_cols = e6_num_cols
sc_film = StandardScaler()
film_feats = sc_film.fit_transform(df[film_feat_cols].values.astype(np.float32))

film_feats = np.nan_to_num(film_feats, nan=0.0, posinf=0.0, neginf=0.0)
print(f"  Features de filme (etapa6): {film_feats.shape[1]}")

K_SMOOTH_LOO = 10

def _loo_smooth_gat(pid, fid, store):
    others = [r for f2, r in store.get(pid, []) if f2 != fid]
    c = len(others)
    return (sum(others) + K_SMOOTH_LOO * GLOBAL_AVG) / (c + K_SMOOTH_LOO) if c else GLOBAL_AVG

def _role_stats_gat(vals, d_role, tc, cmap):
    GA = GLOBAL_AVG
    if not vals:
        return [GA, GA, 0., 0., GA, GA]
    ws = [len(d_role.get(p, [])) for p in cmap.get(tc, []) if p in d_role]
    return [
        float(np.mean(vals)),
        float(max(vals)),
        float(np.std(vals)) if len(vals) > 1 else 0.,
        float(sum(1 for v in vals if v >= 7.0)),
        float(np.mean(sorted(vals, reverse=True)[:3])),
        float(np.average(vals, weights=ws)) if ws and len(ws)==len(vals) else float(np.mean(vals)),
    ]

_g_dir = defaultdict(list); _g_wri = defaultdict(list)
_g_act = defaultdict(list); _g_all = defaultdict(list)
_ratings = df['rating'].values
for _i in range(len(df)):
    _tc = df.iloc[_i]['movie_id']; _r = _ratings[_i]
    for _p in crew_map_dir.get(_tc, []): _g_dir[_p].append((_tc, _r))
    for _p in crew_map_wri.get(_tc, []): _g_wri[_p].append((_tc, _r))
    for _p in crew_map_act.get(_tc, []): _g_act[_p].append((_tc, _r))
    for _p in crew_map_all.get(_tc, []): _g_all[_p].append((_tc, _r))

_loo_rows = []
for _i in range(len(df)):
    _tc = df.iloc[_i]['movie_id']
    dv = [_loo_smooth_gat(p, _tc, _g_dir) for p in crew_map_dir.get(_tc, []) if p in _g_dir]
    wv = [_loo_smooth_gat(p, _tc, _g_wri) for p in crew_map_wri.get(_tc, []) if p in _g_wri]
    av = [_loo_smooth_gat(p, _tc, _g_act) for p in crew_map_act.get(_tc, []) if p in _g_act]
    lv = [_loo_smooth_gat(p, _tc, _g_all) for p in crew_map_all.get(_tc, []) if p in _g_all]
    _loo_rows.append(
        _role_stats_gat(dv, _g_dir, _tc, crew_map_dir) +
        _role_stats_gat(wv, _g_wri, _tc, crew_map_wri) +
        _role_stats_gat(av, _g_act, _tc, crew_map_act) +
        _role_stats_gat(lv, _g_all, _tc, crew_map_all)
    )

_loo_arr = np.array(_loo_rows, dtype=np.float32)
sc_loo = StandardScaler()
_loo_scaled = np.nan_to_num(sc_loo.fit_transform(_loo_arr), nan=0.0)
film_feats = np.concatenate([film_feats, _loo_scaled], axis=1)
print(f"  + LOO simétrico (dir/wri/act/all): 24 features")
print(f"  Total features de filme: {film_feats.shape[1]}")

print("[5/7] Construindo grafo PyG heterogêneo...")

p2f_act = [[], []]; p2f_dir = [[], []]; p2f_wri = [[], []]
for (pid, fid), lbl in edge_types.items():
    if pid not in person_idx or fid not in film_idx: continue
    pi = person_idx[pid]; fi = film_idx[fid]
    if lbl == 'ATUOU_EM':   p2f_act[0].append(pi); p2f_act[1].append(fi)
    elif lbl == 'DIRIGIU':  p2f_dir[0].append(pi); p2f_dir[1].append(fi)
    elif lbl == 'ESCRITO_POR': p2f_wri[0].append(pi); p2f_wri[1].append(fi)

def to_edge(lists):
    if not lists[0]: return torch.zeros(2,0,dtype=torch.long)
    return torch.tensor(lists, dtype=torch.long)

data = HeteroData()
data['film'].x    = torch.tensor(film_feats, dtype=torch.float)
data['person'].x  = torch.tensor(person_feats, dtype=torch.float)
data['person','act','film'].edge_index   = to_edge(p2f_act)
data['person','dir','film'].edge_index   = to_edge(p2f_dir)
data['person','wri','film'].edge_index   = to_edge(p2f_wri)

data['film','r_act','person'].edge_index = data['person','act','film'].edge_index.flip(0)
data['film','r_dir','person'].edge_index = data['person','dir','film'].edge_index.flip(0)
data['film','r_wri','person'].edge_index = data['person','wri','film'].edge_index.flip(0)

n_film, n_per = film_feats.shape[1], person_feats.shape[1]
print(f"  Grafo: {len(all_persons):,} pessoas, {len(df):,} filmes")
for k, v in data.edge_index_dict.items():
    print(f"    {k}: {v.shape[1]:,} arestas")

import os as _os
import torch as _torch
_torch.set_num_threads(_os.cpu_count() or 4)

class HeteroGAT2(nn.Module):
    def __init__(self, n_film_feat, n_per_feat, hidden=64, heads=2, dropout=0.3):
        super().__init__()
        h = hidden * heads

        self.proj_film = nn.Linear(n_film_feat, h)
        self.proj_per  = nn.Linear(n_per_feat,  h)
        self.norm_in_f = nn.LayerNorm(h)
        self.norm_in_p = nn.LayerNorm(h)

        self.gat_act1 = GATConv((-1,-1), hidden, heads=heads, dropout=dropout, add_self_loops=False)
        self.gat_dir1 = GATConv((-1,-1), hidden, heads=heads, dropout=dropout, add_self_loops=False)
        self.gat_wri1 = GATConv((-1,-1), hidden, heads=heads, dropout=dropout, add_self_loops=False)
        self.agg1     = nn.Linear(h*3, h)
        self.norm1_f  = nn.LayerNorm(h)

        self.gat_ract = GATConv((-1,-1), hidden, heads=heads, dropout=dropout, add_self_loops=False)
        self.gat_rdir = GATConv((-1,-1), hidden, heads=heads, dropout=dropout, add_self_loops=False)
        self.gat_rwri = GATConv((-1,-1), hidden, heads=heads, dropout=dropout, add_self_loops=False)
        self.agg2     = nn.Linear(h*3, h)
        self.norm2_p  = nn.LayerNorm(h)

        self.head = nn.Sequential(
            nn.Linear(h*2, hidden*2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden*2, hidden),
            nn.GELU(),
            nn.Dropout(dropout/2),
            nn.Linear(hidden, 1),
        )

    def forward(self, film_x, per_x, edge_dict):
        hf = F.gelu(self.norm_in_f(self.proj_film(film_x)))
        hp = F.gelu(self.norm_in_p(self.proj_per(per_x)))
        hf0 = hf

        ei_pf_act = edge_dict[('person','act','film')]
        ei_pf_dir = edge_dict[('person','dir','film')]
        ei_pf_wri = edge_dict[('person','wri','film')]
        ei_fp_act = edge_dict[('film','r_act','person')]
        ei_fp_dir = edge_dict[('film','r_dir','person')]
        ei_fp_wri = edge_dict[('film','r_wri','person')]

        fa = self.gat_act1((hp, hf), ei_pf_act) if ei_pf_act.shape[1]>0 else torch.zeros_like(hf)
        fd = self.gat_dir1((hp, hf), ei_pf_dir) if ei_pf_dir.shape[1]>0 else torch.zeros_like(hf)
        fw = self.gat_wri1((hp, hf), ei_pf_wri) if ei_pf_wri.shape[1]>0 else torch.zeros_like(hf)
        hf = F.gelu(self.norm1_f(hf + self.agg1(torch.cat([fa, fd, fw], dim=-1))))

        pa = self.gat_ract((hf, hp), ei_fp_act) if ei_fp_act.shape[1]>0 else torch.zeros_like(hp)
        pd = self.gat_rdir((hf, hp), ei_fp_dir) if ei_fp_dir.shape[1]>0 else torch.zeros_like(hp)
        pw = self.gat_rwri((hf, hp), ei_fp_wri) if ei_fp_wri.shape[1]>0 else torch.zeros_like(hp)
        hp = F.gelu(self.norm2_p(hp + self.agg2(torch.cat([pa, pd, pw], dim=-1))))

        out = self.head(torch.cat([hf0, hf], dim=-1))
        return out.squeeze(-1)

print("\n[6/7] Treinamento 5-Fold OOF (GAT)...")

y    = df['rating'].values
ymean = y.mean()
n    = len(df)
oof  = np.zeros(n)
kf   = KFold(n_splits=5, shuffle=True, random_state=42)

data = data.to(DEVICE)
film_x_full = data['film'].x
per_x_full  = data['person'].x
edge_dict   = {k: v for k,v in data.edge_index_dict.items()}

EPOCHS       = 200
LABEL_SMOOTH = 0.05
CHECK_INTERVAL = 5
PATIENCE       = 10

for fold, (tr_idx, val_idx) in enumerate(kf.split(np.arange(n))):
    tr_t  = torch.tensor(tr_idx,  dtype=torch.long)
    val_t = torch.tensor(val_idx, dtype=torch.long)
    y_tr  = torch.tensor(y[tr_idx], dtype=torch.float, device=DEVICE)
    y_tr_smooth = (1-LABEL_SMOOTH)*y_tr + LABEL_SMOOTH*ymean

    model = HeteroGAT2(n_film, n_per, hidden=64, heads=2, dropout=0.3).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best_val   = np.inf
    best_preds = None
    patience_cnt = 0

    for epoch in range(1, EPOCHS+1):
        model.train()
        opt.zero_grad()
        out = model(film_x_full, per_x_full, edge_dict)
        loss = F.mse_loss(out[tr_t], y_tr_smooth)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if epoch % CHECK_INTERVAL == 0:
            model.eval()
            with torch.no_grad():
                preds = model(film_x_full, per_x_full, edge_dict).cpu().numpy()
            val_mse = np.mean((preds[val_idx] - y[val_idx])**2)
            if val_mse < best_val:
                best_val   = val_mse
                best_preds = preds.copy()
                patience_cnt = 0
            else:
                patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"    fold {fold+1}: early stop epoch={epoch}  val_RMSE={best_val**.5:.4f}")
                break

    oof[val_idx] = best_preds[val_idx]
    r2f = 1 - np.sum((best_preds[val_idx]-y[val_idx])**2)/np.sum((y[val_idx]-y[val_idx].mean())**2)
    print(f"  Fold {fold+1}/5  R²={r2f:.4f}  best_RMSE={best_val**.5:.4f}")

r2_raw  = r2_score(y, oof)
rmse_raw = np.sqrt(mean_squared_error(y, oof))
print(f"\n  GAT (pré-calibração): R²={r2_raw:.4f}  RMSE={rmse_raw:.4f}  std={oof.std():.4f}")

oof_iso = np.zeros(n)
for tr_i, val_i in KFold(5, shuffle=True, random_state=7).split(np.arange(n)):
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(oof[tr_i], y[tr_i])
    oof_iso[val_i] = iso.predict(oof[val_i])

r2_iso  = r2_score(y, oof_iso)
rm_iso  = np.sqrt(mean_squared_error(y, oof_iso))
print(f"  GAT (pós-calibração): R²={r2_iso:.4f}  RMSE={rm_iso:.4f}  std={oof_iso.std():.4f}")

elapsed = __import__('time').time() - t0
print(f"\n{'='*70}")
print(f"  {'Modelo':<50} {'R²':>7}  {'RMSE':>7}")
print(f"  {'─'*70}")
for lbl, r2v, rmse_v in [
    ('GNN Etapa 9a (SAGEConv, sem LOO)',           0.357,  0.804),
    ('GAT Etapa 12b (4 heads + prior)',             0.5949, 0.6379),
    ('Ensemble Etapa 6 (referência)',               0.6795, 0.5675),
]:
    print(f"  {lbl:<50} {r2v:>7.4f}  {rmse_v:>7.4f}")
print(f"  {'─'*70}")
print(f"  {'Etapa14 GAT (pré-calibração)':<50} {r2_raw:>7.4f}  {rmse_raw:>7.4f}")
print(f"  {'Etapa14 GAT (pós-calibração)':<50} {r2_iso:>7.4f}  {rm_iso:>7.4f}")
print(f"  {'='*70}")
print(f"\n  ΔR² vs GAT 12b:  {r2_iso-0.5949:+.4f}")
print(f"  ΔR² vs Etapa 6:  {r2_iso-0.6795:+.4f}")
print(f"  Tempo: {elapsed:.1f}s")

print("\n[7/7] Salvando...")
rows = [
    {'modelo':'GNN Etapa 9a (SAGEConv)',            'R2':0.357,  'RMSE':0.804},
    {'modelo':'GAT Etapa 12b (4 heads + prior)',    'R2':0.5949, 'RMSE':0.6379},
    {'modelo':'Etapa14 GAT (pré-calibração)',       'R2':round(r2_raw,4), 'RMSE':round(rmse_raw,4)},
    {'modelo':'Etapa14 GAT (pós-calibração)',       'R2':round(r2_iso,4), 'RMSE':round(rm_iso,4)},
]
pd.DataFrame(rows).to_csv(f'{BASE}/gat_resultados.csv', index=False)

df_out = df[['movie_id','title','rating']].copy()
df_out['oof_gat']     = oof
df_out['oof_gat_iso'] = oof_iso
df_out['residuo']     = y - oof_iso
df_out.to_csv(f'{BASE}/gat_predicoes.csv', index=False)

print("Salvo: gat_resultados.csv | gat_predicoes.csv")
print("Concluído.")

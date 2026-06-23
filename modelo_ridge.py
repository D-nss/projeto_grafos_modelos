import os
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.abspath(__file__))

FEATURES = [
    'cast_deg_max', 'cast_pr_max', 'community_avg_rating', 'cast_pr_mean',
    'cast_bc_mean', 'genre_action', 'genre_drama', 'genre_comedy',
    'n_cast', 'year_proxy', 'genre_animation', 'cast_bc_max',
    'genre_horror', 'genre_romance', 'n_distinct_comms', 'genre_mystery',
    'genre_sci_fi', 'genre_biography', 'genre_fantasy', 'community_size',
    'genre_family', 'genre_thriller', 'cast_deg_mean', 'genre_adventure',
    'genre_history', 'community_entropy', 'genre_crime', 'community_std_rating',
]
TARGET = 'rating'

print("=" * 60)
print("MODELO 1 — Ridge Regression (Baseline, sem LOO)")
print("  Features: grafo estrutural (28 colunas)")
print("  Data leak: NÃO")
print("=" * 60)

df = pd.read_csv(f'{BASE}/etapa3_dataset.csv').dropna(subset=FEATURES + [TARGET])
X  = df[FEATURES].values.astype(float)
y  = df[TARGET].values.astype(float)
print(f"\nDataset: {len(df):,} filmes, {len(FEATURES)} features")

kf  = KFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(df))

for fold, (tr, val) in enumerate(kf.split(X)):
    sc = StandardScaler()
    X_tr = sc.fit_transform(X[tr])
    X_val = sc.transform(X[val])
    m = Ridge(alpha=1.0)
    m.fit(X_tr, y[tr])
    oof[val] = m.predict(X_val)
    print(f"  Fold {fold+1}/5  R²={r2_score(y[val], oof[val]):.4f}")

r2   = r2_score(y, oof)
rmse = np.sqrt(mean_squared_error(y, oof))

print(f"\n{'='*60}")
print(f"  Ridge — sem LOO, sem data leak")
print(f"  R²   = {r2:.4f}")
print(f"  RMSE = {rmse:.4f}")
print(f"{'='*60}")

corrs = [(f, float(np.corrcoef(df[f].values, y)[0, 1])) for f in FEATURES]
corrs.sort(key=lambda x: abs(x[1]), reverse=True)
print("\nTop 10 features por |correlação de Pearson|:")
for f, r in corrs[:10]:
    print(f"  {f:<35} r = {r:+.4f}")

out = df[['movie_id', 'title', 'rating']].copy()
out['oof_ridge'] = oof
out['residuo']   = y - oof
out.to_csv(f'{BASE}/ridge_predicoes.csv', index=False)

import csv
with open(f'{BASE}/ridge_resultados.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['modelo', 'R2', 'RMSE', 'data_leak'])
    w.writeheader()
    w.writerow({'modelo': 'Ridge (sem LOO)', 'R2': round(r2, 4), 'RMSE': round(rmse, 4), 'data_leak': 'Não'})

print("\nSalvo: ridge_predicoes.csv | ridge_resultados.csv")

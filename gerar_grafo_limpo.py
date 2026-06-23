import json, os, re, pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(f'{BASE}/etapa3_dataset.csv')
valid_movies  = set(df['movie_id'].astype(str))

with open(f'{BASE}/louvain_clean_result.json') as f:
    valid_persons = set(json.load(f)['assignments'].keys())

print(f"Filmes validos  : {len(valid_movies):,}")
print(f"Pessoas validas : {len(valid_persons):,}")

RE_NODE   = re.compile(r'<node id="([^"]+)"[^>]*labels=":([^"]+)"')
RE_NODE_ID = re.compile(r'<data key="id">([^<]+)</data>')
RE_EDGE   = re.compile(r'<edge [^>]*source="([^"]+)"[^>]*target="([^"]+)"')

in_path  = f'{BASE}/grafo.graphml'
out_path = f'{BASE}/grafo_limpo.graphml'

node_keep = set()
with open(in_path, encoding='utf-8') as f:
    for line in f:
        m = RE_NODE.search(line)
        if not m:
            continue
        gid, label = m.group(1), m.group(2)
        m2 = RE_NODE_ID.search(line)
        if not m2:
            continue
        imdb_id = m2.group(1)
        if label == 'Movie'  and imdb_id in valid_movies:
            node_keep.add(gid)
        elif label == 'Person' and imdb_id in valid_persons:
            node_keep.add(gid)

print(f"Nos a manter    : {len(node_keep):,}")

print("Passagem 2: escrevendo grafo_limpo.graphml...")
kept_nodes = kept_edges = removed_nodes = removed_edges = 0

with open(in_path, encoding='utf-8') as fin,     open(out_path, 'w', encoding='utf-8') as fout:
    for line in fin:
        mn = RE_NODE.search(line)
        if mn:
            if mn.group(1) in node_keep:
                fout.write(line); kept_nodes += 1
            else:
                removed_nodes += 1
            continue
        me = RE_EDGE.search(line)
        if me:
            if me.group(1) in node_keep and me.group(2) in node_keep:
                fout.write(line); kept_edges += 1
            else:
                removed_edges += 1
            continue
        fout.write(line)

print(f"\nResultado:")
print(f"  Nos mantidos    : {kept_nodes:,}  (removidos: {removed_nodes:,})")
print(f"  Arestas mantidas: {kept_edges:,}  (removidas: {removed_edges:,})")
size = os.path.getsize(out_path)
print(f"  Arquivo: {out_path}  ({size/1024/1024:.1f} MB)")

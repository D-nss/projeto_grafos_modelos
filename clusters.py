from neo4j import GraphDatabase
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import to_rgba
import warnings
import logging

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger(__name__)

NEO4J_URI      = "bolt://localhost:7687"
NEO4J_USER     = "neo4j"
NEO4J_PASSWORD = "12345678"

PROP_RATING  = "rating"
PROP_GENRES  = "genres"
PROP_TITLE   = "title"
PROP_ID      = "id"

GRAPH_NAME = "grafo-cinema"

PROP_COMMUNITY = "louvain_community"

LOUVAIN_SEED = 42

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

def run(query: str, params: dict = None) -> list[dict]:

    with driver.session() as session:
        result = session.run(query, params or {})
        return [r.data() for r in result]

def drop_graph_if_exists(name: str) -> None:

    run(f"CALL gds.graph.drop('{name}', false) YIELD graphName")
    log.info(f"Projeção '{name}' removida (ou não existia).")


print("=" * 60)
print("  1.2 · PROJEÇÃO DO GRAFO EM MEMÓRIA")
print("=" * 60)

run("CREATE INDEX person_id_idx IF NOT EXISTS FOR (p:Person) ON (p.id)")
run("CREATE INDEX movie_id_idx  IF NOT EXISTS FOR (m:Movie)  ON (m.id)")


run("MATCH ()-[r:COLLABORATED_WITH]->() DELETE r")

run("""
    MATCH (m:Movie)<-[:ACTED_IN|DIRECTED|WRITTEN_BY]-(p1:Person)
    MATCH (m)<-[:ACTED_IN|DIRECTED|WRITTEN_BY]-(p2:Person)
    WHERE id(p1) < id(p2)
    WITH p1, p2, count(DISTINCT m) AS shared
    MERGE (p1)-[r:COLLABORATED_WITH]-(p2)
    SET r.weight = shared
""")

n_colab = run("MATCH ()-[r:COLLABORATED_WITH]-() RETURN count(r)/2 AS total")[0]["total"]
log.info(f"  COLLABORATED_WITH criados: {n_colab:,} arestas Person–Person")

drop_graph_if_exists(GRAPH_NAME)

proj_result = run(f"""
    CALL gds.graph.project(
        '{GRAPH_NAME}',
        'Person',
        {{
            COLLABORATED_WITH: {{
                orientation: 'UNDIRECTED',
                properties: ['weight']
            }}
        }}
    )
    YIELD graphName, nodeCount, relationshipCount, projectMillis
""")

proj = proj_result[0]
_nc  = proj.get("nodeCount", "?")
_rc  = proj.get("relationshipCount", "?")
_ms  = proj.get("projectMillis", "?")
log.info(

)

print("\n" + "=" * 60)
print("  1.3 · LOUVAIN — MODO STATS (sem escrita)")
print("=" * 60)

stats = run(f"""
    CALL gds.louvain.stats('{GRAPH_NAME}', {{
        maxIterations:              10,
        maxLevels:                  10,
        tolerance:                  0.0001,
        relationshipWeightProperty: 'weight',
        includeIntermediateCommunities: false
    }})
    YIELD communityCount,
          modularity,
          modularities,
          ranLevels,
          computeMillis
""")[0]

print(f"\n  Resultado do STATS:")
print(f"  {'Comunidades detectadas':<35} {stats['communityCount']:>10,}")
print(f"  {'Modularidade final (Q)':<35} {stats['modularity']:>10.4f}")
print(f"  {'Níveis executados':<35} {stats['ranLevels']:>10}")
print(f"  {'Tempo de cômputo':<35} {stats['computeMillis']:>9} ms")

if stats['modularities']:
    print(f"\n  Modularidade por nível (convergência):")
    for i, q in enumerate(stats['modularities']):
        barra = "█" * int(q * 40)
        print(f"    Nível {i+1}: Q={q:.4f}  {barra}")

Q = stats['modularity']
if Q >= 0.5:
    interpretacao = "FORTE — estrutura de comunidade muito bem definida"
elif Q >= 0.3:
    interpretacao = "MODERADA — estrutura de comunidade relevante"
elif Q >= 0.1:
    interpretacao = "FRACA — alguma estrutura, mas ruído significativo"
else:
    interpretacao = "NEGLIGENCIÁVEL — grafo próximo do aleatório"

print(f"\n  Interpretação da modularidade: {interpretacao}")
print(f"  → Declare Q={Q:.4f} na Seção de Resultados do artigo.")

print("\n" + "=" * 60)
print("  1.4 · LOUVAIN — MODO WRITE")
print("=" * 60)

write_result = run(f"""
    CALL gds.louvain.write('{GRAPH_NAME}', {{
        writeProperty:              '{PROP_COMMUNITY}',
        maxIterations:              10,
        maxLevels:                  10,
        tolerance:                  0.0001,
        relationshipWeightProperty: 'weight',
        includeIntermediateCommunities: false
    }})
    YIELD communityCount,
          modularity,
          ranLevels,
          nodePropertiesWritten,
          writeMillis
""")[0]

log.info(

)

print(f"\n  Propriedade '{PROP_COMMUNITY}' escrita em {write_result['nodePropertiesWritten']:,} nós.")
print(f"  Comunidades finais: {write_result['communityCount']:,}")
print(f"  Modularidade final: {write_result['modularity']:.4f}")

print("\n" + "=" * 60)
print("  1.4b · ATRIBUIÇÃO DE COMUNIDADE AOS FILMES")
print("=" * 60)

run(f"MATCH (m:Movie) REMOVE m.{PROP_COMMUNITY}")

run(f"""
    MATCH (m:Movie)<-[:ACTED_IN|DIRECTED|WRITTEN_BY]-(p:Person)
    WHERE p.{PROP_COMMUNITY} IS NOT NULL
    WITH m, p.{PROP_COMMUNITY} AS comm, count(*) AS freq
    WITH m, comm, freq
    ORDER BY freq DESC, comm ASC
    WITH m, collect(comm)[0] AS modal_community
    SET m.{PROP_COMMUNITY} = modal_community
""")

run(f"""
    MATCH (m:Movie)
    WHERE m.{PROP_COMMUNITY} IS NULL
    SET m.{PROP_COMMUNITY} = -1
""")

n_movies_comm = run(f"""
    MATCH (m:Movie)
    WHERE m.{PROP_COMMUNITY} >= 0
    RETURN count(m) AS n
""")[0]["n"]

n_movies_isolated = run(f"""
    MATCH (m:Movie)
    WHERE m.{PROP_COMMUNITY} = -1
    RETURN count(m) AS n
""")[0]["n"]

log.info(f"  Filmes com comunidade atribuída : {n_movies_comm:,}")
log.info(f"  Filmes isolados (sem elenco)    : {n_movies_isolated:,}")
print(f"\n  Filmes com comunidade atribuída : {n_movies_comm:,}")
print(f"  Filmes isolados (community = -1): {n_movies_isolated:,}")

print("\n" + "=" * 60)
print("  1.5 · ANÁLISE DAS COMUNIDADES")
print("=" * 60)

dist_raw = run(f"""
    MATCH (n)
    WHERE n.{PROP_COMMUNITY} IS NOT NULL
      AND n.{PROP_COMMUNITY} >= 0
    RETURN n.{PROP_COMMUNITY}       AS community_id,
           labels(n)[0]             AS node_type,
           count(n)                 AS node_count
    ORDER BY node_count DESC
""")
df_dist = pd.DataFrame(dist_raw)

df_community_size = (
    df_dist.groupby("community_id")["node_count"]
    .sum()
    .reset_index()
    .rename(columns={"node_count": "total_nodes"})
    .sort_values("total_nodes", ascending=False)
    .reset_index(drop=True)
)

df_type_pivot = df_dist.pivot_table(
    index="community_id",
    columns="node_type",
    values="node_count",
    aggfunc="sum",
    fill_value=0
).reset_index()
df_community_full = df_community_size.merge(df_type_pivot, on="community_id", how="left")

n_comunidades = len(df_community_full)

has_movie  = "Movie"  in df_community_full.columns
has_person = "Person" in df_community_full.columns
if has_movie and has_person:
    df_mistas = df_community_full[
        (df_community_full["Movie"] > 0) & (df_community_full["Person"] > 0)
    ]
    n_mistas = len(df_mistas)
else:
    df_mistas = df_community_full.copy()
    n_mistas = n_comunidades

print(f"\n  Total de comunidades detectadas : {n_comunidades:,}")
print(f"  Comunidades mistas (Movie+Person): {n_mistas:,}")
print(f"  Maior comunidade                : {df_community_full['total_nodes'].max():,} nós")
print(f"  Mediana de tamanho              : {df_community_full['total_nodes'].median():.0f} nós")
print(f"  Comunidades com ≥ 10 nós        : {(df_community_full['total_nodes'] >= 10).sum():,}")
print(f"  Comunidades com ≥ 50 nós        : {(df_community_full['total_nodes'] >= 50).sum():,}")

print("\n  Top-20 maiores comunidades (com composição Movie/Person):")
print(df_community_full.head(20).to_string(index=False))

rating_por_comunidade = run(f"""
    MATCH (m:Movie)
    WHERE m.{PROP_COMMUNITY} IS NOT NULL
      AND m.{PROP_COMMUNITY} >= 0
      AND m.{PROP_RATING} IS NOT NULL
    RETURN m.{PROP_COMMUNITY}          AS community_id,
           count(m)                    AS n_movies,
           avg(m.{PROP_RATING})        AS avg_rating,
           stDev(m.{PROP_RATING})      AS std_rating,
           min(m.{PROP_RATING})        AS min_rating,
           max(m.{PROP_RATING})        AS max_rating,
           percentileCont(m.{PROP_RATING}, 0.5) AS median_rating
    ORDER BY n_movies DESC
""")
df_rating = pd.DataFrame(rating_por_comunidade)

df_rating_valido = df_rating[df_rating["n_movies"] >= 3].copy()

print(f"\n  Comunidades com ≥ 3 filmes: {len(df_rating_valido):,}")
print(f"\n  Rating médio global       : {df_rating_valido['avg_rating'].mean():.3f}")
print(f"  Desvio entre comunidades  : {df_rating_valido['avg_rating'].std():.3f}")
print(f"  Rating máx (comunidade)   : {df_rating_valido['avg_rating'].max():.3f}")
print(f"  Rating mín (comunidade)   : {df_rating_valido['avg_rating'].min():.3f}")

print("\n  Top-15 comunidades por rating médio (mín. 3 filmes):")
top_rating = df_rating_valido.nlargest(15, "avg_rating")[
    ["community_id", "n_movies", "avg_rating", "std_rating", "median_rating"]
]
print(top_rating.to_string(index=False))

from scipy import stats as scipy_stats

grupos_rating = run(f"""
    MATCH (m:Movie)
    WHERE m.{PROP_COMMUNITY} IS NOT NULL
      AND m.{PROP_COMMUNITY} >= 0
      AND m.{PROP_RATING} IS NOT NULL
    WITH m.{PROP_COMMUNITY} AS cid, collect(m.{PROP_RATING}) AS ratings
    WHERE size(ratings) >= 3
    RETURN cid, ratings
""")

f_stat, p_val = 0.0, 1.0

if len(grupos_rating) >= 2:
    amostras = [g["ratings"] for g in grupos_rating]
    f_stat, p_val = scipy_stats.f_oneway(*amostras)
    print(f"\n  ANOVA (rating ~ comunidade):")
    print(f"    F = {f_stat:.2f}  |  p = {p_val:.4e}")
    if p_val < 0.05:
        print("    → Diferença SIGNIFICATIVA entre comunidades (p < 0.05).")
        print("    → Use este resultado na Seção de Análise do artigo!")
    else:
        print("    → Diferença não-significativa. Comunidades têm ratings similares.")

genero_por_comunidade = run(f"""
    MATCH (m:Movie)
    WHERE m.{PROP_COMMUNITY} IS NOT NULL
      AND m.{PROP_COMMUNITY} >= 0
      AND m.{PROP_GENRES} IS NOT NULL
    WITH m.{PROP_COMMUNITY} AS cid,
         split(m.{PROP_GENRES}, ',') AS genre_list
    UNWIND genre_list AS genero
    WITH cid, trim(genero) AS genero
    WHERE genero <> '' AND genero <> 'Unknown'
    RETURN cid,
           genero,
           count(*) AS freq
    ORDER BY cid, freq DESC
""")
df_genero = pd.DataFrame(genero_por_comunidade)

if not df_genero.empty:
    df_genero_dom = (
        df_genero.sort_values("freq", ascending=False)
        .drop_duplicates(subset="cid", keep="first")
        .rename(columns={"cid": "community_id", "genero": "dominant_genre"})
        [["community_id", "dominant_genre", "freq"]]
        .reset_index(drop=True)
    )
    print(f"\n  Distribuição de gênero dominante entre comunidades:")
    print(df_genero_dom["dominant_genre"].value_counts().to_string())

print("\n" + "=" * 60)
print("  1.6 · EXPORTAÇÃO PARA DATAFRAME")
print("=" * 60)

filmes_raw = run(f"""
    MATCH (m:Movie)
    WHERE m.{PROP_COMMUNITY} IS NOT NULL
      AND m.{PROP_COMMUNITY} >= 0
    RETURN m.{PROP_ID}         AS movie_id,
           m.{PROP_TITLE}      AS title,
           m.{PROP_RATING}     AS rating,
           m.{PROP_GENRES}     AS genres,
           m.{PROP_COMMUNITY}  AS movie_community
    ORDER BY movie_id
""")
df_movies = pd.DataFrame(filmes_raw)

df_movies = df_movies.merge(
    df_community_full[["community_id", "total_nodes"]].rename(
        columns={"community_id": "movie_community", "total_nodes": "community_size"}
    ),
    on="movie_community", how="left"
)
df_movies = df_movies.merge(
    df_rating[["community_id", "n_movies", "avg_rating", "std_rating"]].rename(
        columns={
            "community_id": "movie_community",
            "n_movies":     "community_n_movies",
            "avg_rating":   "community_avg_rating",
            "std_rating":   "community_std_rating",
        }
    ),
    on="movie_community", how="left"
)

if not df_genero.empty:
    df_movies = df_movies.merge(
        df_genero_dom[["community_id", "dominant_genre"]].rename(
            columns={"community_id": "movie_community"}
        ),
        on="movie_community", how="left"
    )

df_movies["imdb_id_num"] = (
    df_movies["movie_id"]
    .str.replace("tt", "", regex=False)
    .astype(float, errors="ignore")
)
id_min = df_movies["imdb_id_num"].min()
id_max = df_movies["imdb_id_num"].max()
df_movies["year_proxy"] = (
    1890 + (df_movies["imdb_id_num"] - id_min) / (id_max - id_min) * (2024 - 1890)
).round(0).astype("Int64")

print(f"\n  Shape do DataFrame: {df_movies.shape}")
print(f"\n  Primeiras linhas:")
print(df_movies.head(10).to_string(index=False))
print(f"\n  Info:")
print(df_movies.dtypes.to_string())
print(f"\n  Nulos por coluna:")
print(df_movies.isnull().sum().to_string())

df_movies.to_csv(r"./etapa1_movies_communities.csv", index=False)
log.info("DataFrame salvo: etapa1_movies_communities.csv")

df_community_export = df_community_full.merge(
    df_rating[["community_id", "n_movies", "avg_rating", "std_rating",
                           "min_rating", "max_rating", "median_rating"]],
    on="community_id", how="left"
)
if not df_genero.empty:
    df_community_export = df_community_export.merge(
        df_genero_dom, on="community_id", how="left"
    )
df_community_export.to_csv(
    "./etapa1_community_metrics.csv", index=False
)
log.info("Métricas de comunidade salvas: etapa1_community_metrics.csv")

print("\n" + "=" * 60)
print("  1.7 · GERANDO FIGURAS")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    "Análise de Comunidades — Louvain (Grafo Bipartido Pessoa-Filme)",
    fontsize=13, fontweight="bold", y=1.01
)

ax = axes[0, 0]
sizes = df_community_full["total_nodes"].values
sizes_sorted = np.sort(sizes)[::-1]
ax.loglog(
    range(1, len(sizes_sorted)+1), sizes_sorted,
       "o", markersize=3, color="#7F77DD", alpha=0.7, label="Comunidades"
)
ax.axhline(y=np.median(sizes), color="#D85A30", linestyle="--",
           linewidth=1, label=f"Mediana={np.median(sizes):.0f}")
ax.set_title("Distribuição de tamanho — log-log", fontsize=11)
ax.set_xlabel("Rank da comunidade")
ax.set_ylabel("Tamanho (nós)")
ax.legend(fontsize=8)
ax.grid(True, which="both", linestyle="--", linewidth=0.4, alpha=0.5)

ax = axes[0, 1]
if has_movie and has_person and len(df_community_full) >= 2:
    top15 = df_community_full.head(15).copy()
    top15["label"] = [f"C{int(cid)}" for cid in top15["community_id"]]
    x = np.arange(len(top15))
    w = 0.4
    ax.bar(x - w/2, top15["Movie"],  width=w, label="Movie",  color="#7F77DD", alpha=0.85)
    ax.bar(x + w/2, top15["Person"], width=w, label="Person", color="#1D9E75", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(top15["label"], rotation=45, ha="right", fontsize=7)
    ax.set_title("Composição Movie vs Person (top-15 comunidades)", fontsize=11)
    ax.set_xlabel("Comunidade")
    ax.set_ylabel("Nº de nós")
    ax.legend(fontsize=8)
else:
    ax.hist(
        df_community_full["total_nodes"].clip(upper=100),
        bins=40, color="#1D9E75", edgecolor="none", alpha=0.85
    )
    ax.set_title("Histograma de tamanho (truncado em 100)", fontsize=11)
    ax.set_xlabel("Tamanho da comunidade (nós)")
    ax.set_ylabel("Nº de comunidades")
    ax.axvline(x=np.median(sizes), color="#D85A30", linestyle="--",
               linewidth=1, label=f"Mediana={np.median(sizes):.0f}")
    ax.legend(fontsize=8)

ax = axes[1, 0]
top30_cids = df_rating_valido.nlargest(30, "n_movies")["community_id"].tolist()

filmes_top30 = run(f"""
    MATCH (m:Movie)
    WHERE m.{PROP_COMMUNITY} IN {top30_cids}
      AND m.{PROP_RATING} IS NOT NULL
    RETURN m.{PROP_COMMUNITY} AS cid, m.{PROP_RATING} AS rating
""")
df_top30 = pd.DataFrame(filmes_top30)

if not df_top30.empty:
    grupos = [
        df_top30[df_top30["cid"] == cid]["rating"].values
        for cid in top30_cids if cid in df_top30["cid"].values
    ]
    ax.boxplot(grupos, patch_artist=True,
               boxprops=dict(facecolor="#7F77DD", alpha=0.6),
               medianprops=dict(color="#D85A30", linewidth=1.5),
               whiskerprops=dict(color="#555"),
               capprops=dict(color="#555"),
               flierprops=dict(marker=".", markersize=2, alpha=0.3))
    ax.set_title("Rating por comunidade (top-30 por nº filmes)", fontsize=11)
    ax.set_xlabel("Comunidade (rank por nº de filmes)")
    ax.set_ylabel(f"IMDb Rating ('{PROP_RATING}')")
    ax.axhline(y=df_movies["rating"].mean(), color="#1D9E75",
               linestyle="--", linewidth=1,
               label=f"Média global={df_movies['rating'].mean():.2f}")
    ax.legend(fontsize=8)
    if p_val < 0.05:
        ax.set_title(
            f"Rating × Comunidade  (ANOVA  p={p_val:.3f})",
            fontsize=10
        )

ax = axes[1, 1]
if not df_genero.empty:
    genero_counts = df_genero_dom["dominant_genre"].value_counts().head(15)
    cores = plt.cm.Set3(np.linspace(0, 1, len(genero_counts)))
    bars = ax.barh(genero_counts.index, genero_counts.values,
                   color=cores, edgecolor="none")
    ax.set_title("Gênero dominante das comunidades (top-15)", fontsize=11)
    ax.set_xlabel("Nº de comunidades")
    for bar, val in zip(bars, genero_counts.values):
        ax.text(val + 0.3, bar.get_y() + bar.get_height()/2,
                str(val), va="center", fontsize=8)
else:
    ax.text(0.5, 0.5, "Dados de gênero indisponíveis",
            ha="center", va="center", transform=ax.transAxes, fontsize=11)
    ax.set_title("Gênero dominante por comunidade", fontsize=11)

plt.tight_layout()
plt.savefig(
    "./fig_etapa1_comunidades.png",
    dpi=150, bbox_inches="tight"
)
plt.close()
log.info("Figura salva: fig_etapa1_comunidades.png")

persons_community = run(f"""
    MATCH (p:Person)
    WHERE p.{PROP_COMMUNITY} IS NOT NULL
    RETURN p.{PROP_ID}         AS person_id,
           p.{PROP_COMMUNITY}  AS person_community
""")
df_persons_comm = pd.DataFrame(persons_community)
df_persons_comm.to_csv(
    "./etapa1_persons_community.csv", index=False
)
log.info(

)

drop_graph_if_exists(GRAPH_NAME)
driver.close()

print(f"""
{'═'*60}

  Algoritmo          : Louvain Ponderado (GDS)
  Orientação         : UNDIRECTED (colaboração simétrica)
  Peso da aresta     : COLLABORATED_WITH.weight (filmes em comum)
  Nós processados    : {_nc} Persons
  Arestas processadas: {_rc}
  Comunidades Person : {write_result['communityCount']:,}
  Comunidades mistas : {n_mistas:,} (Person + Movie)
  Modularidade (Q)   : {write_result['modularity']:.4f}  [{interpretacao}]
  Prop. escrita      : '{PROP_COMMUNITY}' em Person (Louvain)
                       '{PROP_COMMUNITY}' em Movie (moda do elenco)
  Filmes atribuídos  : {n_movies_comm:,} | Isolados: {n_movies_isolated:,}

{'═'*60}
""")

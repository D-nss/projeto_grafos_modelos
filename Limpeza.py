from neo4j import GraphDatabase
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from collections import Counter
import warnings
import logging

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

NEO4J_URI      = "bolt://localhost:7687"
NEO4J_USER     = "neo4j"
NEO4J_PASSWORD = "12345678"

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

MODO = "INSPECIONAR"

BACKUP_TSV_PATH = "/caminho/para/title.basics.tsv"
MIN_VOTES_RESTAURACAO = 10_000

def run(query: str, params: dict = None) -> list[dict]:

    with driver.session() as session:
        result = session.run(query, params or {})
        return [r.data() for r in result]

def delete_in_batches(query: str, params: dict = None, batch_size: int = 5000, label: str = "") -> int:

    p = {**(params or {}), "batch_size": batch_size}
    total = 0
    while True:
        resultado = run(query, p)
        deletados = resultado[0]["deletados"] if resultado else 0
        total += deletados
        if deletados == 0:
            break
        log.info(f"  {label}: {total} removidos até agora...")
    log.info(f"  {label}: concluído — total = {total}")
    return total

def diagnostico(label: str = "Diagnóstico") -> pd.DataFrame:

    q_nodes = """
        MATCH (n)
        RETURN labels(n)[0] AS tipo, count(n) AS total
        ORDER BY tipo
    """
    q_rels = """
        MATCH ()-[r]->()
        RETURN type(r) AS tipo, count(r) AS total
        ORDER BY tipo
    """
    nos  = pd.DataFrame(run(q_nodes))
    rels = pd.DataFrame(run(q_rels))

    print(f"\n{'═'*55}")
    print(f"  {label}")
    print(f"{'═'*55}")
    print("  NÓS:")
    print(nos.to_string(index=False))
    print("\n  RELACIONAMENTOS:")
    print(rels.to_string(index=False))
    print(f"{'═'*55}\n")
    return nos, rels

snap_antes = diagnostico("SNAPSHOT INICIAL")

props_movie_raw  = run("MATCH (m:Movie)  RETURN keys(m) AS props LIMIT 1")
props_person_raw = run("MATCH (p:Person) RETURN keys(p) AS props LIMIT 1")
chaves_movie  = set(props_movie_raw[0]["props"])  if props_movie_raw  else set()
chaves_person = set(props_person_raw[0]["props"]) if props_person_raw else set()

print(f"\n  Propriedades detectadas — Movie  : {sorted(chaves_movie)}")
print(f"  Propriedades detectadas — Person : {sorted(chaves_person)}")

def _achar_prop(chaves: set, candidatos: list) -> str | None:
    for c in candidatos:
        if c in chaves:
            return c
    return None

PROP_RATING      = _achar_prop(chaves_movie,  ["averageRating","average_rating","rating","imdbRating","score"])
PROP_VOTES       = _achar_prop(chaves_movie,  ["numVotes","num_votes","votes","voteCount"])
PROP_YEAR        = _achar_prop(chaves_movie,  ["startYear","start_year","year","releaseYear","ano"])
PROP_GENRES      = _achar_prop(chaves_movie,  ["genres","genre","generos"])
PROP_NAME_PERSON = _achar_prop(chaves_person, ["primaryName","primary_name","name","nome"])

print(f"\n  Mapeamento: rating='{PROP_RATING}' | votos='{PROP_VOTES}' | "
                                                                                       )

if MODO == "INSPECIONAR":

    print("\n" + "═"*55)
    print("  MODO INSPECIONAR — nenhuma alteração realizada.")
    print("  Verifique o mapeamento acima e, se estiver correto,")
    print("  altere MODO = 'LIMPAR' e execute novamente.")
    print("═"*55)
    driver.close()
    import sys; sys.exit(0)

elif MODO == "RESTAURAR":

    print("\n" + "═"*55)
    print("  MODO RESTAURAR")
    print("═"*55)

    import os
    if not os.path.exists(BACKUP_TSV_PATH):
        raise FileNotFoundError(

        )

    ids_orfaos = run("""
        MATCH ()-[r]->(m)
        WHERE NOT (m:Movie) AND (type(r) IN ['ACTED_IN','DIRECTED','WRITTEN_BY'])
        RETURN DISTINCT m.tconst AS tconst
    """)

    if not ids_orfaos:

        log.info("  Nenhuma aresta órfã encontrada. Verificando nós sem label...")
    else:
        tconsts_orfaos = {r["tconst"] for r in ids_orfaos if r["tconst"]}
        log.info(f"  {len(tconsts_orfaos)} IDs de filmes a restaurar.")

        path_ratings = BACKUP_TSV_PATH.replace("title.basics", "title.ratings")
        if os.path.exists(path_ratings):
            df_ratings = pd.read_csv(path_ratings, sep="\t", na_values="\\N")
            df_ratings = df_ratings[df_ratings["tconst"].isin(tconsts_orfaos)]
        else:
            df_ratings = pd.DataFrame(columns=["tconst","averageRating","numVotes"])
            log.warning(f"  title.ratings.tsv não encontrado em {path_ratings}. Ratings não serão restaurados.")

        df_basics = pd.read_csv(BACKUP_TSV_PATH, sep="\t", na_values="\\N",
                                usecols=["tconst","titleType","primaryTitle","startYear","genres"])
        df_basics = df_basics[df_basics["tconst"].isin(tconsts_orfaos)]

        df_restore = df_basics.merge(df_ratings, on="tconst", how="left")
        log.info(f"  Restaurando {len(df_restore)} nós Movie...")

        criados = 0
        for _, row in df_restore.iterrows():
            run("""
                MERGE (m:Movie {tconst: $tconst})
                SET m.primaryTitle  = $titulo,
                    m.startYear     = $ano,
                    m.genres        = $generos,
                    m.averageRating = $rating,
                    m.numVotes      = $votos
            """, {
                "tconst":  row["tconst"],
                "titulo":  str(row.get("primaryTitle", "")),
                "ano":     int(row["startYear"]) if pd.notna(row.get("startYear")) else None,
                "generos": str(row.get("genres", "Unknown")),
                "rating":  float(row["averageRating"]) if pd.notna(row.get("averageRating")) else None,
                "votos":   int(row["numVotes"]) if pd.notna(row.get("numVotes")) else None,
            })
            criados += 1

        log.info(f"  Restauração concluída: {criados} nós Movie recriados.")
        diagnostico("APÓS RESTAURAÇÃO")

    driver.close()
    import sys; sys.exit(0)

if PROP_RATING is None:
    raise ValueError(

    )

print("=" * 55)
print("  0.2 · ANÁLISE DE COMPONENTES CONEXOS (WCC)")
print("=" * 55)

run("CALL gds.graph.drop('grafo-limpeza', false) YIELD graphName")

run("""
    CALL gds.graph.project(
        'grafo-limpeza',
        ['Movie', 'Person'],
        {
            ACTED_IN:   { orientation: 'UNDIRECTED' },
            DIRECTED:   { orientation: 'UNDIRECTED' },
            WRITTEN_BY: { orientation: 'UNDIRECTED' }
        }
    )
""")
log.info("Projeção 'grafo-limpeza' criada com sucesso.")

stats_wcc = run("""
    CALL gds.wcc.stats('grafo-limpeza')
    YIELD componentCount, componentDistribution
    RETURN componentCount,
           componentDistribution.min        AS comp_min_size,
           componentDistribution.max        AS comp_max_size,
           componentDistribution.mean       AS comp_mean_size,
           componentDistribution.p50        AS comp_p50,
           componentDistribution.p90        AS comp_p90,
           componentDistribution.p99        AS comp_p99
""")[0]

print("\nEstatísticas WCC (antes da poda):")
for k, v in stats_wcc.items():
    print(f"  {k:<30} {v}")

run("""
    CALL gds.wcc.write('grafo-limpeza', {
        writeProperty: 'wcc_componentId'
    })
    YIELD nodePropertiesWritten, componentCount
""")
log.info("Propriedade 'wcc_componentId' escrita em todos os nós.")

comp_dist = run("""
    MATCH (n)
    WHERE n.wcc_componentId IS NOT NULL
    RETURN n.wcc_componentId AS componentId,
           count(n)          AS tamanho
    ORDER BY tamanho DESC
    LIMIT 20
""")
df_comp = pd.DataFrame(comp_dist)
print("\nTop-20 maiores componentes conexos:")
print(df_comp.to_string(index=False))

lcc_id   = df_comp.iloc[0]["componentId"]
lcc_size = df_comp.iloc[0]["tamanho"]
total_nos = sum(df_comp["tamanho"])

print(f"\n  → Maior componente (LCC): ID={lcc_id}, tamanho={lcc_size} nós")

todos_comps = run("""
    MATCH (n)
    WHERE n.wcc_componentId IS NOT NULL
    RETURN n.wcc_componentId AS componentId, count(n) AS tamanho
    ORDER BY tamanho DESC
""")
df_todos = pd.DataFrame(todos_comps)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))

top30 = df_todos.head(30)
axes[0].bar(range(len(top30)), top30["tamanho"], color="#7F77DD", edgecolor="none")
axes[0].set_title("Tamanho dos 30 maiores componentes WCC", fontsize=11)
axes[0].set_xlabel("Componente (ordenado por tamanho)")
axes[0].set_ylabel("Número de nós")
axes[0].axvline(x=0, color="#D85A30", linestyle="--", linewidth=1.2, label=f"LCC (n={lcc_size})")
axes[0].legend(fontsize=9)

axes[1].hist(np.log10(df_todos["tamanho"] + 1), bins=40, color="#1D9E75", edgecolor="none", alpha=0.85)
axes[1].set_title("Distribuição log₁₀(tamanho) — todos os componentes", fontsize=11)
axes[1].set_xlabel("log₁₀(tamanho do componente)")
axes[1].set_ylabel("Frequência")

plt.tight_layout()
plt.savefig("fig_wcc_distribuicao.png", dpi=150, bbox_inches="tight")
plt.close()
log.info("Figura salva: fig_wcc_distribuicao.png")

print("\n" + "=" * 55)
print("  0.3 · REMOÇÃO DE COMPONENTES FORA DO LCC")
print("=" * 55)

fora_lcc = run("""
    MATCH (n)
    WHERE n.wcc_componentId <> $lcc_id
    RETURN count(n) AS total_removidos
""", {"lcc_id": lcc_id})[0]["total_removidos"]

print(f"  Nós fora do LCC a serem removidos: {fora_lcc}")

delete_in_batches(
    query="""
        MATCH (n)
        WHERE n.wcc_componentId <> $lcc_id
        WITH n LIMIT $batch_size
        DETACH DELETE n
        RETURN count(n) AS deletados
    """,
    params={"lcc_id": lcc_id},
    batch_size=5000,
    label="Remoção fora-LCC"
)

log.info(f"Remoção do fora-LCC concluída. {fora_lcc} nós deletados.")
snap_pos_lcc = diagnostico("APÓS RETENÇÃO DO LCC")

print("=" * 55)
print("  0.4 · ANÁLISE DE DISTRIBUIÇÃO DE GRAU (PERSON)")
print("=" * 55)

run("CALL gds.graph.drop('grafo-limpeza', false) YIELD graphName")
run("""
    CALL gds.graph.project(
        'grafo-limpeza',
        ['Movie', 'Person'],
        {
            ACTED_IN:   { orientation: 'UNDIRECTED' },
            DIRECTED:   { orientation: 'UNDIRECTED' },
            WRITTEN_BY: { orientation: 'UNDIRECTED' }
        }
    )
""")

graus_raw = run("""
    MATCH (p:Person)
    WITH p,
         size([(p)-[:ACTED_IN]->()  | 1]) AS filmes_atuou,
         size([(p)-[:DIRECTED]->()  | 1]) AS filmes_dirigiu,
         size([(p)-[:WRITTEN_BY]->()| 1]) AS filmes_escreveu
    WITH p,
         filmes_atuou + filmes_dirigiu + filmes_escreveu AS grau_total
    RETURN grau_total, count(p) AS qtd_persons
    ORDER BY grau_total ASC
""")
df_grau = pd.DataFrame(graus_raw)
print("\nDistribuição de grau (Person) — primeiras linhas:")
print(df_grau.head(20).to_string(index=False))

grau_expanded = np.repeat(df_grau["grau_total"].values, df_grau["qtd_persons"].values)
print(f"\n  Mínimo  : {grau_expanded.min()}")
print(f"  Mediana : {np.median(grau_expanded):.0f}")
print(f"  Média   : {grau_expanded.mean():.2f}")
print(f"  p90     : {np.percentile(grau_expanded, 90):.0f}")
print(f"  p95     : {np.percentile(grau_expanded, 95):.0f}")
print(f"  Máximo  : {grau_expanded.max()}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))

counts, bins = np.histogram(grau_expanded, bins=np.logspace(0, np.log10(grau_expanded.max()+1), 60))
axes[0].loglog(bins[:-1], counts + 1, "o", markersize=3, color="#7F77DD", alpha=0.7)
axes[0].set_title("Distribuição de grau — escala log-log (Person)", fontsize=11)
axes[0].set_xlabel("Grau (filmes participados)")
axes[0].set_ylabel("Frequência")
axes[0].grid(True, which="both", linestyle="--", linewidth=0.4, alpha=0.5)

sorted_graus = np.sort(grau_expanded)
cdf = np.arange(1, len(sorted_graus)+1) / len(sorted_graus)
axes[1].plot(sorted_graus, cdf, color="#1D9E75", linewidth=1.5)
axes[1].set_xlim(0, np.percentile(sorted_graus, 98))
axes[1].set_title("CDF do grau — Person (zoom p98)", fontsize=11)
axes[1].set_xlabel("Grau (filmes participados)")
axes[1].set_ylabel("Proporção acumulada de nós")
axes[1].grid(True, linestyle="--", linewidth=0.4, alpha=0.5)

for thresh, cor, lbl in [(2, "#D85A30", "min=2"), (3, "#BA7517", "min=3"), (5, "#533AB7", "min=5")]:
    frac = (grau_expanded < thresh).mean()
    axes[1].axvline(thresh, color=cor, linestyle="--", linewidth=1, label=f"{lbl} → remove {frac:.1%}")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig_degree_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
log.info("Figura salva: fig_degree_distribution.png")

MIN_DEGREE = 2

print(f"\n  Limiar escolhido: min_degree = {MIN_DEGREE}")

persons_remover = run("""
    MATCH (p:Person)
    WITH p,
         size([(p)-[:ACTED_IN]->()  | 1]) +
         size([(p)-[:DIRECTED]->()  | 1]) +
         size([(p)-[:WRITTEN_BY]->()| 1]) AS grau_total
    WHERE grau_total < $min_deg
    RETURN count(p) AS total
""", {"min_deg": MIN_DEGREE})[0]["total"]

print(f"  Persons a remover (grau < {MIN_DEGREE}): {persons_remover}")
frac_removida = persons_remover / len(grau_expanded)
print(f"  Fração do total: {frac_removida:.2%}")

delete_in_batches(
    query="""
        MATCH (p:Person)
        WITH p,
             size([(p)-[:ACTED_IN]->()   | 1]) +
             size([(p)-[:DIRECTED]->()   | 1]) +
             size([(p)-[:WRITTEN_BY]->() | 1]) AS grau_total
        WHERE grau_total < $min_deg
        WITH p LIMIT $batch_size
        DETACH DELETE p
        RETURN count(p) AS deletados
    """,
    params={"min_deg": MIN_DEGREE},
    batch_size=5000,
    label=f"Poda min_degree<{MIN_DEGREE}"
)

log.info(f"Poda de baixo grau concluída. {persons_remover} Person removidos.")

filmes_isolados = run("""
    MATCH (m:Movie)
    WHERE NOT (m)<-[:ACTED_IN]-()
      AND NOT (m)<-[:DIRECTED]-()
      AND NOT (m)<-[:WRITTEN_BY]-()
    RETURN count(m) AS total
""")[0]["total"]

print(f"\n  Filmes sem nenhum relacionamento após poda: {filmes_isolados}")

if filmes_isolados > 0:
    delete_in_batches(
        query="""
            MATCH (m:Movie)
            WHERE NOT (m)<-[:ACTED_IN]-()
              AND NOT (m)<-[:DIRECTED]-()
              AND NOT (m)<-[:WRITTEN_BY]-()
            WITH m LIMIT $batch_size
            DETACH DELETE m
            RETURN count(m) AS deletados
        """,
        batch_size=2000,
        label="Remoção filmes isolados (cascata)"
    )
    log.info(f"{filmes_isolados} filmes isolados removidos (poda cascata).")

snap_pos_poda = diagnostico("APÓS PODA DE BAIXO GRAU")

print("=" * 55)
print("  0.5 · AUTO-LOOPS E ARESTAS DUPLICADAS")
print("=" * 55)

auto_loops = run("""
    MATCH (n)-[r]->(n)
    RETURN type(r) AS tipo, count(r) AS total
""")
print(f"\n  Auto-loops encontrados: {auto_loops or '→ Nenhum (OK)'}")

duplicatas = run("""
    MATCH (p:Person)-[r:ACTED_IN]->(m:Movie)
    WITH p, m, collect(r) AS rels
    WHERE size(rels) > 1
    RETURN count(*) AS pares_com_duplicata,
           sum(size(rels) - 1) AS arestas_excedentes
""")
print(f"  Duplicatas ACTED_IN: {duplicatas}")

duplicatas_dir = run("""
    MATCH (p:Person)-[r:DIRECTED]->(m:Movie)
    WITH p, m, collect(r) AS rels
    WHERE size(rels) > 1
    RETURN count(*) AS pares_com_duplicata,
           sum(size(rels) - 1) AS arestas_excedentes
""")
print(f"  Duplicatas DIRECTED: {duplicatas_dir}")

run("""
    MATCH (p:Person)-[r:ACTED_IN]->(m:Movie)
    WITH p, m, collect(r) AS rels
    WHERE size(rels) > 1
    WITH rels[1..] AS excedentes
    UNWIND excedentes AS rel
    DELETE rel
""")
run("""
    MATCH (p:Person)-[r:DIRECTED]->(m:Movie)
    WITH p, m, collect(r) AS rels
    WHERE size(rels) > 1
    WITH rels[1..] AS excedentes
    UNWIND excedentes AS rel
    DELETE rel
""")
run("""
    MATCH (p:Person)-[r:WRITTEN_BY]->(m:Movie)
    WITH p, m, collect(r) AS rels
    WHERE size(rels) > 1
    WITH rels[1..] AS excedentes
    UNWIND excedentes AS rel
    DELETE rel
""")
log.info("Verificação e remoção de duplicatas concluída.")

print("=" * 55)
print("  0.6 · VERIFICAÇÃO DE PROPRIEDADES CRÍTICAS")
print("=" * 55)

props_movie = run("MATCH (m:Movie) RETURN keys(m) AS props LIMIT 1")
props_person = run("MATCH (p:Person) RETURN keys(p) AS props LIMIT 1")

chaves_movie  = set(props_movie[0]["props"])  if props_movie  else set()
chaves_person = set(props_person[0]["props"]) if props_person else set()

print(f"\n  Propriedades reais do nó Movie  : {sorted(chaves_movie)}")
print(f"  Propriedades reais do nó Person : {sorted(chaves_person)}")

def _achar_prop(chaves: set, candidatos: list[str]) -> str | None:

    for c in candidatos:
        if c in chaves:
            return c
    return None

PROP_RATING = _achar_prop(chaves_movie, [
                   "averageRating", "average_rating", "rating", "imdbRating", "imdb_rating", "score"
])
PROP_VOTES = _achar_prop(chaves_movie, [
              "numVotes", "num_votes", "votes", "numvotes", "voteCount", "vote_count"
])
PROP_YEAR = _achar_prop(chaves_movie, [
               "startYear", "start_year", "year", "releaseYear", "release_year", "ano"
])
PROP_GENRES = _achar_prop(chaves_movie, [
            "genres", "genre", "generos", "gêneros"
])
PROP_NAME_PERSON = _achar_prop(chaves_person, [
                 "primaryName", "primary_name", "name", "nome", "nomeArtista"
])

print(f"\n  Mapeamento de propriedades detectado:")
print(f"    Rating    → '{PROP_RATING}'  (alvo de predição)")
print(f"    Votos     → '{PROP_VOTES}'")
print(f"    Ano       → '{PROP_YEAR}'")
print(f"    Gêneros   → '{PROP_GENRES}'")
print(f"    Nome (P.) → '{PROP_NAME_PERSON}'")

if PROP_RATING is None:
    raise ValueError(

    )

total_movies_atual = run("MATCH (m:Movie) RETURN count(m) AS total")[0]["total"]
print(f"\n  Total de filmes no grafo agora: {total_movies_atual}")

LIMITE_SEGURANCA = 0.10

sem_rating = run(f"""
    MATCH (m:Movie)
    WHERE m.{PROP_RATING} IS NULL
    RETURN count(m) AS total
""")[0]["total"]

print(f"\n  Filmes sem '{PROP_RATING}': {sem_rating}")

if sem_rating > 0:
    fracao = sem_rating / total_movies_atual
    if fracao > LIMITE_SEGURANCA:
        log.error(

        )
    else:
        run(f"""
            MATCH (m:Movie)
            WHERE m.{PROP_RATING} IS NULL
            DETACH DELETE m
        """)
        log.warning(f"  {sem_rating} filmes sem rating removidos ({fracao:.1%} do total — dentro do limite).")

if PROP_YEAR:
    sem_ano = run(f"""
        MATCH (m:Movie)
        WHERE m.{PROP_YEAR} IS NULL
        RETURN count(m) AS total
    """)[0]["total"]
    print(f"  Filmes sem '{PROP_YEAR}': {sem_ano}")

    if sem_ano > 0:
        res_med = run(f"""
            MATCH (m:Movie)
            WHERE m.{PROP_YEAR} IS NOT NULL
            RETURN percentileCont(toFloat(m.{PROP_YEAR}), 0.5) AS med
        """)
        mediana_ano = int(res_med[0]["med"]) if res_med and res_med[0]["med"] else 2000
        run(f"""
            MATCH (m:Movie)
            WHERE m.{PROP_YEAR} IS NULL
            SET m.{PROP_YEAR} = $ano
        """, {"ano": mediana_ano})
        log.info(f"  '{PROP_YEAR}' imputado com mediana={mediana_ano} para {sem_ano} filmes.")
else:
    log.warning("  Propriedade de ano não encontrada — feature temporal será omitida nas próximas etapas.")

if PROP_GENRES:
    sem_genero = run(f"""
        MATCH (m:Movie)
        WHERE m.{PROP_GENRES} IS NULL
           OR toString(m.{PROP_GENRES}) = '\\N'
           OR toString(m.{PROP_GENRES}) = ''
        RETURN count(m) AS total
    """)[0]["total"]
    print(f"  Filmes sem '{PROP_GENRES}': {sem_genero}")

    if sem_genero > 0:
        run(f"""
            MATCH (m:Movie)
            WHERE m.{PROP_GENRES} IS NULL
               OR toString(m.{PROP_GENRES}) = '\\N'
               OR toString(m.{PROP_GENRES}) = ''
            SET m.{PROP_GENRES} = 'Unknown'
        """)
        log.info(f"  '{PROP_GENRES}'='Unknown' atribuído a {sem_genero} filmes.")
else:
    log.warning("  Propriedade de gênero não encontrada — feature de gênero será omitida nas próximas etapas.")

if PROP_NAME_PERSON:
    sem_nome = run(f"""
        MATCH (p:Person)
        WHERE p.{PROP_NAME_PERSON} IS NULL
        RETURN count(p) AS total
    """)[0]["total"]
    print(f"  Persons sem '{PROP_NAME_PERSON}': {sem_nome} (apenas informativo)")
else:
    log.warning("  Propriedade de nome de Person não encontrada.")


run("CALL gds.graph.drop('grafo-limpeza', false) YIELD graphName")

snap_final = diagnostico("SNAPSHOT FINAL (pós-limpeza completa)")

print("\n" + "═" * 55)
print("  RELATÓRIO COMPARATIVO DE LIMPEZA")
print("═" * 55)

rel_data = {
    "Etapa": [
        "Inicial",
        "Após LCC",
        f"Após poda grau>={MIN_DEGREE}",
        "Final",
    ],
    "Nós": [snap_antes[0], snap_pos_lcc[0], snap_pos_poda[0], snap_final[0]],
    "Arestas": [snap_antes[0], snap_pos_lcc[0], snap_pos_poda[0], snap_final[0]],
}

driver.close()
log.info("Pipeline de limpeza concluído. Driver Neo4j fechado.")

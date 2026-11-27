TITULO = "Melhorar modelos: dados melhores, transformações e conjuntos"
MISSAO = (
    "O último capítulo técnico ensina a melhorar um modelo sem trocar de algoritmo:\n"
    "- **escolher dados melhores** (seleção de atributos);\n"
    "- **transformar** os atributos (PCA, fatoração);\n"
    "- **combinar modelos** (*ensembles*).\n\n"
    "O ponto TDD é crucial: toda transformação aprendida (escala, seleção, PCA) tem de ser ajustada **só no treino**. "
    "Você vai escrever um teste que **pega o vazamento** de dados e depois o pipeline que o evita. O capítulo final "
    "do livro é um mapa dos algoritmos, e você termina com a tabela de todos eles nos imóveis."
)
ENTREGA = "o módulo `PKG/melhorar.py` (pipeline sem vazamento, seleção de atributos e comparação de conjuntos) com o teste de vazamento, e o quadro final dos algoritmos."
LEITURA = [("Picking Better Data", 192), ("Feature Transformation and Matrix Factorization", 199), ("Ensemble Learning", 202),
           ("Chapter 11. Putting It Together: Conclusion", 207)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "**Vazamento:** selecionar atributos com **todos** os dados e só depois fazer a validação cruzada dá uma "
     "nota otimista e falsa. O clássico do livro de Hastie: com dados de ruído puro, a seleção \"vazada\" parece "
     "prever, e a correta dá acaso.\n\n"
     "O antídoto é o `Pipeline`, que reajusta tudo dentro de cada dobra."),

    ("arquivo",
     "**Vermelho.** Escreva os testes:\n"
     "- com **ruído puro** (rótulos aleatórios e 2.000 colunas aleatórias), a avaliação `avaliar_sem_vazamento` "
     "fica perto do acaso (abaixo de 0,65 de acerto);\n"
     "- a `avaliar_com_vazamento` (que seleciona antes de validar) dá uma nota alta e enganosa (acima de 0,75); o "
     "teste **documenta** o erro;\n"
     "- `selecionar(X, y, k)` devolve exatamente k colunas.",
     "test_melhorar.py",
     r'''import numpy as np

from PKG.melhorar import avaliar_sem_vazamento, avaliar_com_vazamento, selecionar


def ruido():
    r = np.random.default_rng(0)
    return r.normal(size=(100, 2000)), r.integers(0, 2, 100)


def test_sem_vazamento_fica_no_acaso():
    X, y = ruido()
    assert avaliar_sem_vazamento(X, y, k=20) < .65


def test_com_vazamento_engana():
    X, y = ruido()
    assert avaliar_com_vazamento(X, y, k=20) > .75


def test_selecionar_devolve_k_colunas():
    X, y = ruido()
    assert selecionar(X, y, 7).shape == (100, 7)'''),

    ("tarefa", "**Rode e veja falhar.**", r'''rodar_testes("PKG/test_melhorar.py")'''),

    ("arquivo",
     "**Verde.** Escreva `melhorar.py` com:\n"
     "- `selecionar(X, y, k)`: `SelectKBest(f_classif, k)`;\n"
     "- `avaliar_com_vazamento(X, y, k)`: seleciona com todos os dados e depois faz a validação cruzada de 5 dobras "
     "de uma `LogisticRegression` (o jeito **errado**);\n"
     "- `avaliar_sem_vazamento(X, y, k)`: a mesma coisa dentro de um `make_pipeline(SelectKBest, "
     "LogisticRegression)` (o jeito certo);\n"
     "- `comparar(modelos, X, y)`: o MAE de validação cruzada de cada modelo de um dicionário.",
     "melhorar.py",
     r'''"""Seleção de atributos sem vazamento e comparação de modelos."""
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline


def selecionar(X, y, k):
    return SelectKBest(f_classif, k=k).fit_transform(X, y)


def avaliar_com_vazamento(X, y, k):
    return float(cross_val_score(LogisticRegression(max_iter=1000), selecionar(X, y, k), y, cv=5).mean())


def avaliar_sem_vazamento(X, y, k):
    pipe = make_pipeline(SelectKBest(f_classif, k=k), LogisticRegression(max_iter=1000))
    return float(cross_val_score(pipe, X, y, cv=5).mean())


def comparar(modelos, X, y, cv=5):
    return pd.Series({nome: -cross_val_score(m, X, y, cv=cv, scoring="neg_mean_absolute_error").mean()
                      for nome, m in modelos.items()}).sort_values().round(0)'''),

    ("tarefa", "**Verde.** Mostre também os dois números do ruído puro.",
     r'''assert rodar_testes("PKG/test_melhorar.py") == 0
from PKG.melhorar import avaliar_sem_vazamento, avaliar_com_vazamento, comparar
r = np.random.default_rng(0); Xr, yr = r.normal(size=(100, 2000)), r.integers(0, 2, 100)
print("com vazamento:", round(avaliar_com_vazamento(Xr, yr, 20), 3), "| sem vazamento:", round(avaliar_sem_vazamento(Xr, yr, 20), 3))'''),

    ("tarefa",
     "**Transformar atributos.** Nos imóveis, crie atributos derivados (distância em km ao Batel com a sua "
     "`haversine` do cap. 2 se tiver feito, ou euclidiana em graus, e área por quarto). Compare o MAE de validação "
     "cruzada de um `Pipeline(StandardScaler, KNeighborsRegressor(9))` com as colunas originais, com as derivadas e "
     "com um `PCA(3)` no meio.",
     r'''from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
df = imoveis(1200)
df["dist_batel"] = np.hypot(df.lat - BAIRROS["Batel"][0], df.lon - BAIRROS["Batel"][1]) * 111
df["area_por_quarto"] = df.area_m2 / df.quartos
orig, deriv = ["lat", "lon", "area_m2", "quartos"], ["lat", "lon", "area_m2", "quartos", "dist_batel", "area_por_quarto"]
print(comparar({"originais": make_pipeline(StandardScaler(), KNeighborsRegressor(9))}, df[orig], df.preco).to_dict())
print(comparar({"derivadas": make_pipeline(StandardScaler(), KNeighborsRegressor(9)),
                "derivadas + PCA(3)": make_pipeline(StandardScaler(), PCA(3), KNeighborsRegressor(9))}, df[deriv], df.preco).to_dict())'''),

    ("tarefa",
     "**Conjuntos e o quadro final.** Compare no MAE de validação cruzada (com os atributos derivados):\n"
     "- KNN;\n"
     "- árvore de decisão;\n"
     "- **bagging** de árvores;\n"
     "- floresta aleatória;\n"
     "- *gradient boosting*;\n"
     "- um `VotingRegressor` do KNN com o boosting.\n\n"
     "Some a linha de base \"mediana do bairro\". É o quadro dos algoritmos que o livro revisita no capítulo 11.",
     r'''from sklearn.ensemble import BaggingRegressor, RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import cross_val_predict
knn = make_pipeline(StandardScaler(), KNeighborsRegressor(9)); gb = GradientBoostingRegressor(random_state=0)
quadro = comparar({"KNN": knn, "árvore": DecisionTreeRegressor(min_samples_leaf=5, random_state=0),
                   "bagging": BaggingRegressor(DecisionTreeRegressor(), 100, random_state=0),
                   "floresta": RandomForestRegressor(200, random_state=0), "boosting": gb,
                   "votação KNN + boosting": VotingRegressor([("knn", knn), ("gb", gb)])}, df[deriv], df.preco)
dobra = np.arange(len(df)) % 5; base = []
for d in range(5):
    med = df[dobra != d].groupby("bairro").preco.median(); te = df[dobra == d]
    base.append(np.mean(np.abs(te.bairro.map(med) - te.preco)))
quadro["linha de base (mediana do bairro)"] = round(float(np.mean(base)))
display(quadro.sort_values().rename("MAE (R$)"))'''),
]

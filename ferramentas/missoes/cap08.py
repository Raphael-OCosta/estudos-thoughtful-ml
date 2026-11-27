TITULO = "Clustering: coortes de clientes sem rótulo"
MISSAO = (
    "O marketing do Rango quer **coortes** de clientes, mas ninguém sabe quais grupos existem. O capítulo 9 trata de "
    "aprender **sem rótulos**:\n"
    "- **k-means**, que você escreve do zero com testes de propriedades (a inércia nunca sobe, cada ponto vai para o "
    "centro mais próximo);\n"
    "- **EM** com mistura de gaussianas;\n"
    "- o **teorema da impossibilidade** de Kleinberg, que lembra que não existe clustering \"certo\": a escolha de "
    "escala e de k é sua."
)
ENTREGA = "o módulo `PKG/agrupamento.py` (k-means do zero e pureza contra rótulos) com testes, e as coortes de clientes descritas."
LEITURA = [("User Cohorts", 172), ("Testing Cluster Mappings", 174), ("K-Means Clustering", 175), ("EM Clustering", 177), ("The Impossibility Theorem", 179)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "O k-means alterna dois passos:\n"
     "1. atribuir cada ponto ao centro mais próximo;\n"
     "2. mover cada centro para a média dos seus pontos.\n\n"
     "A soma das distâncias ao quadrado (a **inércia**) nunca aumenta, mas o resultado depende do começo (use vários "
     "inícios). O **EM** faz o mesmo de forma \"suave\": cada ponto pertence um pouco a cada grupo. Sem rótulos, "
     "teste **propriedades**, não respostas."),

    ("arquivo",
     "**Vermelho.** Escreva os testes de propriedade:\n"
     "- a inércia registrada a cada iteração **nunca sobe**;\n"
     "- no fim, cada ponto está no centro mais próximo;\n"
     "- com três nuvens bem separadas, a `pureza` contra os rótulos verdadeiros é 1;\n"
     "- a mesma semente dá o mesmo resultado;\n"
     "- k = número de pontos dá inércia zero.",
     "test_agrupamento.py",
     r'''import numpy as np
import pytest

from PKG.agrupamento import KMeans, pureza


@pytest.fixture
def nuvens():
    r = np.random.default_rng(0)
    centros = np.array([[0, 0], [10, 10], [0, 10]])
    y = np.repeat([0, 1, 2], 30)
    return centros[y] + r.normal(0, .5, (90, 2)), y


def test_inercia_nunca_sobe(nuvens):
    km = KMeans(3, semente=1).fit(nuvens[0])
    assert all(b <= a + 1e-9 for a, b in zip(km.historico, km.historico[1:]))


def test_cada_ponto_no_centro_mais_proximo(nuvens):
    X = nuvens[0]
    km = KMeans(3, semente=0).fit(X)
    d = ((X[:, None] - km.centros[None]) ** 2).sum(-1)
    assert (d.argmin(1) == km.rotulos).all()


def test_pureza_em_nuvens_separadas(nuvens):
    X, y = nuvens
    assert pureza(y, KMeans(3, inicios=5, semente=0).fit(X).rotulos) == pytest.approx(1)


def test_reprodutivel(nuvens):
    X = nuvens[0]
    assert (KMeans(3, semente=4).fit(X).rotulos == KMeans(3, semente=4).fit(X).rotulos).all()


def test_k_igual_n_tem_inercia_zero():
    X = np.random.default_rng(0).normal(size=(8, 2))
    assert KMeans(8, semente=0).fit(X).inercia == pytest.approx(0)'''),

    ("tarefa", "**Rode e veja falhar.**", r'''rodar_testes("PKG/test_agrupamento.py")'''),

    ("arquivo",
     "**Verde.** Escreva `agrupamento.py` com:\n"
     "- `KMeans(k, inicios=1, max_iter=100, semente=0)`: inicializa com pontos sorteados, alterna os dois passos até "
     "estabilizar e registra a inércia em `historico`. Com vários `inicios`, fica com o de menor inércia. Um grupo "
     "vazio mantém o centro anterior;\n"
     "- `pureza(reais, rotulos)`: para cada grupo, a fração da classe real mais comum, ponderada pelo tamanho.",
     "agrupamento.py",
     r'''"""k-means do zero e métricas de agrupamento."""
import numpy as np
import pandas as pd


class KMeans:
    def __init__(self, k, inicios=1, max_iter=100, semente=0):
        self.k, self.inicios, self.max_iter, self.semente = k, inicios, max_iter, semente

    def _uma(self, X, r):
        centros = X[r.choice(len(X), self.k, replace=False)].copy()
        historico = []
        for _ in range(self.max_iter):
            d = ((X[:, None] - centros[None]) ** 2).sum(-1)
            rotulos = d.argmin(1)
            historico.append(float(d[np.arange(len(X)), rotulos].sum()))
            novos = np.array([X[rotulos == j].mean(0) if np.any(rotulos == j) else centros[j] for j in range(self.k)])
            if np.allclose(novos, centros):
                break
            centros = novos
        d = ((X[:, None] - centros[None]) ** 2).sum(-1)
        rotulos = d.argmin(1)
        historico.append(float(d[np.arange(len(X)), rotulos].sum()))
        return centros, rotulos, historico

    def fit(self, X):
        X = np.asarray(X, float)
        r = np.random.default_rng(self.semente)
        melhor = min((self._uma(X, r) for _ in range(self.inicios)), key=lambda t: t[2][-1])
        self.centros, self.rotulos, self.historico = melhor
        self.inercia = self.historico[-1]
        return self


def pureza(reais, rotulos):
    t = pd.crosstab(pd.Series(np.asarray(rotulos)), pd.Series(np.asarray(reais)))
    return float(t.max(1).sum() / t.values.sum())'''),

    ("tarefa", "**Verde.**", r'''assert rodar_testes("PKG/test_agrupamento.py") == 0'''),

    ("tarefa",
     "**Coortes de clientes.** Com as quatro colunas de comportamento de `clientes()`:\n"
     "- (a) rode o seu k-means **sem padronizar** e **padronizado**, com k=3 e 10 inícios, e compare a pureza contra "
     "o `grupo_real` (que o marketing não teria);\n"
     "- (b) desenhe a inércia para k de 1 a 8 (o \"cotovelo\");\n"
     "- (c) descreva as coortes padronizadas pela média de cada coluna.",
     r'''import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from PKG.agrupamento import KMeans, pureza
df = clientes(); cols = ["pedidos_mes", "ticket_medio", "hora_media", "frac_fim_semana"]
X = df[cols].to_numpy(); Z = (X - X.mean(0)) / X.std(0)
print("pureza sem padronizar:", round(pureza(df.grupo_real, KMeans(3, 10).fit(X).rotulos), 3), "| padronizado:", round(pureza(df.grupo_real, KMeans(3, 10).fit(Z).rotulos), 3))
plt.plot(range(1, 9), [KMeans(k, 5).fit(Z).inercia for k in range(1, 9)], "o-"); plt.xlabel("k"); plt.ylabel("inércia"); plt.show()
km = KMeans(3, 10).fit(Z); display(df.assign(coorte=km.rotulos).groupby("coorte")[cols].mean().round(2))'''),

    ("tarefa",
     "**EM e a impossibilidade.** Ajuste uma `GaussianMixture(3)` (o EM) nos dados padronizados e compare a pureza com "
     "o k-means. Mostre também os 5 clientes **mais indecisos** (a menor probabilidade máxima). Por fim, "
     "multiplique a coluna `hora_media` padronizada por 10 e rode o k-means de novo. A pureza muda: o peso de cada "
     "coluna é uma escolha sua, não do algoritmo, como diz o teorema da impossibilidade.",
     r'''gm = GaussianMixture(3, random_state=0).fit(Z); prob = gm.predict_proba(Z)
print("pureza EM:", round(pureza(df.grupo_real, prob.argmax(1)), 3))
display(df.assign(certeza=prob.max(1).round(3)).nsmallest(5, "certeza"))
Z2 = Z.copy(); Z2[:, 2] *= 10
print("pureza com hora pesando 10×:", round(pureza(df.grupo_real, KMeans(3, 10).fit(Z2).rotulos), 3))'''),
]

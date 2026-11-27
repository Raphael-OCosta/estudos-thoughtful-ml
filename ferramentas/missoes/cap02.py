TITULO = "K vizinhos mais próximos, com testes"
MISSAO = (
    "O Rango Testado quer estimar o preço de apartamentos para o novo serviço de mudança. O capítulo 3 usa o "
    "**KNN**: o preço de um imóvel é a média dos preços dos vizinhos mais parecidos. Você vai escrever o KNN do zero, "
    "guiado por testes:\n"
    "- a **distância** (euclidiana e de Haversine para coordenadas);\n"
    "- a **padronização**, porque a área em m² não pode dominar a latitude;\n"
    "- a escolha de **K** por validação cruzada;\n"
    "- a **maldição da dimensionalidade**."
)
ENTREGA = "o módulo `PKG/knn.py` (distâncias, KNN regressor e escolha de K) com testes, e o erro em reais por valor de K."
LEITURA = [("K-Nearest Neighbors", 38), ("Distances", 39), ("Curse of Dimensionality", 45), ("How Do We Pick K?", 46), ("Valuing Houses in Seattle", 49)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "- O KNN não \"treina\": ele guarda os exemplos e, na previsão, acha os K mais próximos.\n"
     "- Tudo depende da **distância** e da **escala** das variáveis.\n"
     "- Com K pequeno, a previsão é instável (alta variância); com K grande, fica borrada (alto viés).\n"
     "- Em muitas dimensões, todos os pontos ficam igualmente distantes: é a maldição da dimensionalidade."),

    ("arquivo",
     "**Vermelho.** Escreva os testes do KNN:\n"
     "- `euclidiana` de (0,0) a (3,4) é 5;\n"
     "- `haversine` do Centro ao Batel em Curitiba fica entre 1 e 3 km;\n"
     "- com K=1, prever um ponto do próprio treino devolve o valor dele;\n"
     "- com K = n, a previsão é a média de tudo;\n"
     "- o modelo padroniza as colunas (multiplicar uma coluna por 1.000 não muda a previsão).",
     "test_knn.py",
     r'''import numpy as np
import pytest

from PKG.knn import euclidiana, haversine, KNN


def test_euclidiana():
    assert euclidiana(np.array([0, 0]), np.array([3, 4])) == pytest.approx(5)


def test_haversine_centro_batel():
    assert 1 < haversine(-25.4284, -49.2733, -25.4428, -49.2900) < 3


@pytest.fixture
def pontos():
    r = np.random.default_rng(0)
    return r.normal(size=(50, 3)), r.normal(size=50)


def test_k1_devolve_o_proprio_valor(pontos):
    X, y = pontos
    assert KNN(1).fit(X, y).predict(X[:5]) == pytest.approx(y[:5])


def test_k_igual_n_e_a_media(pontos):
    X, y = pontos
    assert KNN(50).fit(X, y).predict(X[:3]) == pytest.approx(np.full(3, y.mean()))


def test_escala_nao_importa(pontos):
    X, y = pontos
    X2 = X.copy()
    X2[:, 0] *= 1000
    assert KNN(5).fit(X, y).predict(X[:5]) == pytest.approx(KNN(5).fit(X2, y).predict(X2[:5]))'''),

    ("tarefa", "**Rode e veja falhar.**", r'''rodar_testes("PKG/test_knn.py")'''),

    ("arquivo",
     "**Verde.** Escreva `knn.py` com:\n"
     "- `euclidiana`;\n"
     "- `haversine(lat1, lon1, lat2, lon2)` em km (raio da Terra 6.371 km);\n"
     "- a classe `KNN(k)`: `fit` guarda a média e o desvio e padroniza; `predict` calcula as distâncias "
     "padronizadas e tira a média dos K vizinhos;\n"
     "- `escolher_k(X, y, ks, dobras=5)`: devolve o MAE de validação cruzada de cada K.",
     "knn.py",
     r'''"""K vizinhos mais próximos, do zero."""
import numpy as np


def euclidiana(a, b):
    return float(np.sqrt(np.sum((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlmb = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return float(2 * 6371 * np.arcsin(np.sqrt(a)))


class KNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.media, self.desvio = X.mean(0), X.std(0) + 1e-12
        self.X, self.y = (X - self.media) / self.desvio, np.asarray(y, float)
        return self

    def predict(self, X):
        Z = (np.asarray(X, float) - self.media) / self.desvio
        d = ((Z[:, None, :] - self.X[None, :, :]) ** 2).sum(-1)
        vizinhos = np.argsort(d, axis=1, kind="stable")[:, :self.k]
        return self.y[vizinhos].mean(1)


def escolher_k(X, y, ks, dobras=5, semente=0):
    X, y = np.asarray(X, float), np.asarray(y, float)
    idx = np.random.default_rng(semente).permutation(len(X))
    partes = np.array_split(idx, dobras)
    resultado = {}
    for k in ks:
        erros = []
        for i in range(dobras):
            te = partes[i]
            tr = np.concatenate([partes[j] for j in range(dobras) if j != i])
            erros.append(np.mean(np.abs(KNN(k).fit(X[tr], y[tr]).predict(X[te]) - y[te])))
        resultado[k] = float(np.mean(erros))
    return resultado'''),

    ("tarefa", "**Verde.**", r'''assert rodar_testes("PKG/test_knn.py") == 0'''),

    ("tarefa",
     "**Escolher K nos imóveis.** Com lat, lon, área e quartos de 1.200 imóveis, calcule o MAE de validação cruzada "
     "para K em 1, 3, 5, 9, 15, 25, 50 e 100 e desenhe a curva. Compare com o KNN **sem** padronização (área em m² "
     "domina): implemente rapidamente com `sklearn.neighbors.KNeighborsRegressor` nas colunas cruas.",
     r'''import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from PKG.knn import KNN, escolher_k, haversine
df = imoveis(1200); X = df[["lat", "lon", "area_m2", "quartos"]].to_numpy(); y = df.preco.to_numpy()
curva = escolher_k(X, y, [1, 3, 5, 9, 15, 25, 50, 100])
plt.plot(list(curva), list(curva.values()), "o-"); plt.xscale("log"); plt.xlabel("K"); plt.ylabel("MAE (R$)"); plt.show()
k_bom = min(curva, key=curva.get); print("melhor K:", k_bom, f"| MAE R$ {curva[k_bom]:,.0f}")
cru = -cross_val_score(KNeighborsRegressor(k_bom), X, y, cv=5, scoring="neg_mean_absolute_error").mean()
print(f"sem padronizar: MAE R$ {cru:,.0f}")'''),

    ("tarefa",
     "**Maldição da dimensionalidade.** Acrescente 0, 5, 20 e 50 colunas de **ruído** aos imóveis e meça o MAE do "
     "KNN padronizado com o melhor K. Depois, com pontos aleatórios uniformes, mostre que a razão entre a menor e a "
     "maior distância a um ponto se aproxima de 1 quando a dimensão cresce.",
     r'''r = np.random.default_rng(0)
for extra in [0, 5, 20, 50]:
    Xr = np.hstack([X, r.normal(size=(len(X), extra))])
    print(f"{extra:>2} colunas de ruído: MAE R$ {escolher_k(Xr, y, [k_bom])[k_bom]:,.0f}")
for dim in [2, 10, 100, 1000]:
    P = r.random((500, dim)); d = np.sqrt(((P[1:] - P[0]) ** 2).sum(1))
    print(f"dimensão {dim:>4}: menor/maior distância = {d.min() / d.max():.2f}")'''),
]

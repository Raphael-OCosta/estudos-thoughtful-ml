TITULO = "Redes neurais do zero: lógica, retropropagação e idiomas"
MISSAO = (
    "O Rango vai abrir em Buenos Aires e Miami, e o suporte precisa saber o **idioma** de cada mensagem. O capítulo "
    "8 constrói redes neurais desde o perceptron. Você vai:\n"
    "- escrever uma rede de uma camada oculta em NumPy, com **retropropagação**;\n"
    "- testar a rede pelo **gradiente numérico** (o teste mais importante de quem escreve backprop);\n"
    "- resolver o **XOR**, que o perceptron não resolve;\n"
    "- classificar frases em português, inglês e espanhol pela frequência de letras."
)
ENTREGA = "o módulo `PKG/rede.py` (rede de uma camada oculta com backprop verificado numericamente) com testes, e um detector de idioma."
LEITURA = [("Boolean Logic", 144), ("Perceptrons", 145), ("How to Construct Feed-Forward Neural Nets", 145), ("Using a Neural Network to Classify a Language", 161)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "Uma camada é `ativação(X W + b)`. A **retropropagação** aplica a regra da cadeia de trás para frente e dá o "
     "gradiente de cada peso.\n\n"
     "Erros em backprop são silenciosos: a rede treina \"mais ou menos\". Por isso, compare o gradiente analítico com "
     "o **numérico**, `(perda(w + h) - perda(w - h)) / 2h`. Se baterem, o código está certo."),

    ("arquivo",
     "**Vermelho.** Escreva os testes:\n"
     "- `prever_proba` devolve probabilidades que somam 1;\n"
     "- o **gradiente analítico** de `gradientes(X, y)` bate com o numérico (diferença relativa menor que 1e-5);\n"
     "- a rede aprende o **XOR** (acerto de 100%);\n"
     "- um perceptron (`ocultos=0`, sem camada oculta) **não** aprende o XOR.",
     "test_rede.py",
     r'''import numpy as np
import pytest

from PKG.rede import Rede

XOR_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
XOR_Y = np.array([0, 1, 1, 0])


def test_probabilidades_somam_um():
    r = Rede(2, 4, 3, semente=0)
    assert np.allclose(r.prever_proba(np.random.default_rng(0).normal(size=(5, 2))).sum(1), 1)


def test_gradiente_bate_com_o_numerico():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(6, 3)), rng.integers(0, 2, 6)
    r = Rede(3, 4, 2, semente=1)
    analitico = r.gradientes(X, y)
    for nome, W in r.parametros().items():
        num = np.zeros_like(W)
        for idx in np.ndindex(W.shape):
            antigo = W[idx]
            W[idx] = antigo + 1e-5; mais = r.perda(X, y)
            W[idx] = antigo - 1e-5; menos = r.perda(X, y)
            W[idx] = antigo
            num[idx] = (mais - menos) / 2e-5
        rel = np.abs(num - analitico[nome]).max() / (np.abs(num).max() + np.abs(analitico[nome]).max() + 1e-12)
        assert rel < 1e-5, nome


def test_aprende_xor():
    r = Rede(2, 8, 2, semente=0).treinar(XOR_X, XOR_Y, epocas=3000, taxa=.5)
    assert (r.prever(XOR_X) == XOR_Y).all()


def test_perceptron_nao_aprende_xor():
    r = Rede(2, 0, 2, semente=0).treinar(XOR_X, XOR_Y, epocas=3000, taxa=.5)
    assert (r.prever(XOR_X) == XOR_Y).mean() < 1'''),

    ("tarefa", "**Rode e veja falhar.**", r'''rodar_testes("PKG/test_rede.py")'''),

    ("arquivo",
     "**Verde.** Escreva `rede.py` com a classe `Rede(entradas, ocultos, classes, semente=0)`:\n"
     "- com `ocultos=0`, é um perceptron (softmax direto);\n"
     "- senão, `tanh` na camada oculta e softmax na saída;\n"
     "- métodos `parametros()` (dicionário de matrizes), `prever_proba`, `prever`, `perda` (entropia cruzada "
     "média), `gradientes(X, y)` (backprop) e `treinar(X, y, epocas, taxa)` (descida do gradiente em lote).",
     "rede.py",
     r'''"""Rede neural de uma camada oculta, do zero, com retropropagação."""
import numpy as np


def _softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


class Rede:
    def __init__(self, entradas, ocultos, classes, semente=0):
        r = np.random.default_rng(semente)
        self.ocultos = ocultos
        if ocultos:
            self.W1 = r.normal(0, 1 / np.sqrt(entradas), (entradas, ocultos)); self.b1 = np.zeros(ocultos)
            self.W2 = r.normal(0, 1 / np.sqrt(ocultos), (ocultos, classes)); self.b2 = np.zeros(classes)
        else:
            self.W2 = r.normal(0, 1 / np.sqrt(entradas), (entradas, classes)); self.b2 = np.zeros(classes)

    def parametros(self):
        p = {"W2": self.W2, "b2": self.b2}
        if self.ocultos:
            p.update({"W1": self.W1, "b1": self.b1})
        return p

    def _frente(self, X):
        H = np.tanh(X @ self.W1 + self.b1) if self.ocultos else X
        return H, _softmax(H @ self.W2 + self.b2)

    def prever_proba(self, X):
        return self._frente(np.asarray(X, float))[1]

    def prever(self, X):
        return self.prever_proba(X).argmax(1)

    def perda(self, X, y):
        P = self.prever_proba(X)
        return float(-np.mean(np.log(P[np.arange(len(y)), y] + 1e-12)))

    def gradientes(self, X, y):
        X = np.asarray(X, float)
        H, P = self._frente(X)
        D = P.copy(); D[np.arange(len(y)), y] -= 1; D /= len(y)
        g = {"W2": H.T @ D, "b2": D.sum(0)}
        if self.ocultos:
            DH = (D @ self.W2.T) * (1 - H ** 2)
            g.update({"W1": X.T @ DH, "b1": DH.sum(0)})
        return g

    def treinar(self, X, y, epocas=1000, taxa=.1):
        y = np.asarray(y)
        for _ in range(epocas):
            for nome, gr in self.gradientes(X, y).items():
                self.parametros()[nome] -= taxa * gr
        return self'''),

    ("tarefa", "**Verde.**", r'''assert rodar_testes("PKG/test_rede.py") == 0'''),

    ("tarefa",
     "**Detector de idioma.** Represente cada frase pela frequência relativa das letras a-z e dos acentos "
     "(á, é, í, ó, ú, ã, õ, ç, ñ). Treine a sua `Rede(35, 16, 3)` com 1.000 frases e teste em 500. Mostre o acerto, "
     "a matriz de confusão e as previsões para três frases suas.",
     r'''from PKG.rede import Rede
LETRAS = list("abcdefghijklmnopqrstuvwxyz") + list("áéíóúãõçñ")
def letras(frase):
    t = frase.lower(); c = np.array([t.count(l) for l in LETRAS], float)
    return c / max(c.sum(), 1)
df = frases_idiomas(); idiomas = sorted(df.idioma.unique()); y = df.idioma.map({k: i for i, k in enumerate(idiomas)}).to_numpy()
X = np.stack(df.frase.map(letras)); Xtr, Xte, ytr, yte = X[:1000], X[1000:], y[:1000], y[1000:]
media, desvio = Xtr.mean(0), Xtr.std(0) + 1e-9
rede = Rede(len(LETRAS), 16, 3, semente=0).treinar((Xtr - media) / desvio, ytr, epocas=2000, taxa=.3)
p = rede.prever((Xte - media) / desvio); print("acerto:", round(float(np.mean(p == yte)), 3))
display(pd.crosstab(pd.Series(yte).map(dict(enumerate(idiomas))), pd.Series(p).map(dict(enumerate(idiomas))), rownames=["real"], colnames=["previsto"]))
for f in ["o motoboy chegou atrasado", "the order is late", "la comida llegó fría"]:
    print(f, "->", idiomas[rede.prever(((letras(f) - media) / desvio)[None])[0]])'''),
]

TITULO = "Máquinas de vetores de suporte: sentimento com testes de comportamento"
MISSAO = (
    "O Rango quer saber o humor dos clientes e transformar isso num indicador por restaurante. O capítulo 7 usa uma "
    "**SVM** linear sobre texto. Aqui o foco do TDD muda: além de testar o código, você testa o **comportamento** do "
    "modelo:\n"
    "- **invariância** (MAIÚSCULAS e \"!!!\" não mudam o sentimento);\n"
    "- **direção** (trocar \"boa\" por \"péssima\" derruba a nota);\n"
    "- **casos mínimos** (a negação inverte).\n\n"
    "Depois você **agrega** o sentimento por restaurante, com o intervalo de confiança."
)
ENTREGA = "o módulo `PKG/sentimento.py` (pipeline TF-IDF + LinearSVC e agregação com intervalo) com testes de comportamento, e o ranking dos restaurantes."
LEITURA = [("The Theory Behind SVMs", 123), ("Sentiment Analyzer", 128), ("Aggregating Sentiment", 139), ("Mapping Sentiment to Bottom Line", 141)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "- A **SVM** procura a reta (o hiperplano) com a **maior margem** entre as classes. O parâmetro `C` troca "
     "margem por erros de treino.\n"
     "- Com texto em TF-IDF, a SVM linear é rápida e forte.\n"
     "- **N-gramas**: com bigramas o modelo vê \"não estava\", mas só com **trigramas** (`ngram_range=(1, 3)`) ele vê \"não estava boa\" inteiro, e a negação passa a inverter o adjetivo.\n"
     "- Testes de comportamento (como no CheckList) pegam falhas que a acurácia esconde."),

    ("arquivo",
     "**Vermelho.** Escreva os testes de comportamento (o modelo é treinado uma vez num fixture com "
     "`avaliacoes(4000, semente=1)`):\n"
     "- acerto no teste acima de 90%;\n"
     "- **invariância:** MAIÚSCULAS e \"!!!\" não mudam a previsão;\n"
     "- **direção:** \"a pizza estava boa\" tem pontuação maior que \"a pizza estava péssima\";\n"
     "- **negação:** \"a pizza não estava boa\" é negativa;\n"
     "- `agregar` devolve uma linha por restaurante, com o limite inferior ≤ a média ≤ o limite superior.",
     "test_sentimento.py",
     r'''import numpy as np
import pytest

from dados import avaliacoes
from PKG.sentimento import treinar, pontuar, agregar


@pytest.fixture(scope="module")
def modelo_e_dados():
    df = avaliacoes(4000, semente=1)
    return treinar(df.iloc[:3000]), df.iloc[3000:]


def test_acerto_minimo(modelo_e_dados):
    m, te = modelo_e_dados
    assert np.mean(m.predict(te.texto) == te.positiva) > .9


@pytest.mark.parametrize("variacao", [str.upper, lambda t: t + "!!!"])
def test_invariancia(modelo_e_dados, variacao):
    m, _ = modelo_e_dados
    frases = ["a pizza estava boa", "a entrega estava atrasada", "a salada não estava fresca"]
    assert list(m.predict(frases)) == list(m.predict([variacao(f) for f in frases]))


def test_direcao(modelo_e_dados):
    m, _ = modelo_e_dados
    assert pontuar(m, ["a pizza estava boa"])[0] > pontuar(m, ["a pizza estava péssima"])[0]


def test_negacao(modelo_e_dados):
    m, _ = modelo_e_dados
    assert m.predict(["a pizza não estava boa"])[0] == 0


def test_agregar(modelo_e_dados):
    m, te = modelo_e_dados
    ag = agregar(m, te)
    assert ag.index.is_unique and (ag.inferior <= ag.media).all() and (ag.media <= ag.superior).all()'''),

    ("tarefa", "**Rode e veja falhar.**", r'''rodar_testes("PKG/test_sentimento.py")'''),

    ("arquivo",
     "**Verde.** Escreva `sentimento.py` com:\n"
     "- `treinar(df, C=1.0)`: um `make_pipeline(TfidfVectorizer(lowercase=True, ngram_range=(1, 3), "
     "token_pattern=r\"(?u)\\b\\w+\\b\"), LinearSVC(C=C))` treinado em `texto` → `positiva`;\n"
     "- `pontuar(modelo, textos)`: a `decision_function`;\n"
     "- `agregar(modelo, df)`: por restaurante, n, a média das previsões positivas e o intervalo de 95% de Wilson.",
     "sentimento.py",
     r'''"""Sentimento com SVM linear e agregação por restaurante."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC


def treinar(df, C=1.0):
    return make_pipeline(TfidfVectorizer(lowercase=True, ngram_range=(1, 3), token_pattern=r"(?u)\b\w+\b"),
                         LinearSVC(C=C)).fit(df.texto, df.positiva)


def pontuar(modelo, textos):
    return modelo.decision_function(list(textos))


def _wilson(k, n, z=1.96):
    p = k / n
    centro = (p + z * z / (2 * n)) / (1 + z * z / n)
    meia = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centro - meia, centro + meia


def agregar(modelo, df):
    d = df.assign(prev=modelo.predict(df.texto))
    linhas = {}
    for rest, g in d.groupby("restaurante"):
        inf, sup = _wilson(g.prev.sum(), len(g))
        linhas[rest] = {"n": len(g), "media": g.prev.mean(), "inferior": inf, "superior": sup}
    return pd.DataFrame(linhas).T.astype({"n": int})'''),

    ("tarefa", "**Verde.**", r'''assert rodar_testes("PKG/test_sentimento.py") == 0'''),

    ("tarefa",
     "**Unigramas, bigramas, trigramas e C.** Compare o acerto no teste por formato (com e sem \"não\") de uma SVM só com "
     "unigramas, outra com bigramas e outra com trigramas. Depois varra `C` em 0,01, 0,1, 1 e 10.",
     r'''from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from PKG.sentimento import treinar, pontuar, agregar
df = avaliacoes(); tr, te = df.iloc[:4500], df.iloc[4500:]; tem_nao = te.texto.str.lower().str.contains("não ")
for ng in [(1, 1), (1, 2), (1, 3)]:
    m = make_pipeline(TfidfVectorizer(ngram_range=ng, token_pattern=r"(?u)\b\w+\b"), LinearSVC()).fit(tr.texto, tr.positiva)
    ok = m.predict(te.texto) == te.positiva
    print(f"n-gramas {ng}: com 'não' {ok[tem_nao].mean():.3f} | sem 'não' {ok[~tem_nao].mean():.3f}")
for C in [.01, .1, 1, 10]:
    print(f"C={C}: acerto {np.mean(treinar(tr, C).predict(te.texto) == te.positiva):.3f}")'''),

    ("tarefa",
     "**Do sentimento ao negócio.** Agregue por restaurante no teste e mostre os 5 piores e os 5 melhores pela "
     "média. Depois ordene pelo **limite inferior** de Wilson: quem muda de posição e por quê? (Dica: olhe o n.)",
     r'''ag = agregar(treinar(tr), te).round(3)
print("piores pela média:"); display(ag.sort_values("media").head(5))
print("melhores pela média:"); display(ag.sort_values("media", ascending=False).head(5))
print("melhores pelo limite inferior:"); display(ag.sort_values("inferior", ascending=False).head(5))'''),
]

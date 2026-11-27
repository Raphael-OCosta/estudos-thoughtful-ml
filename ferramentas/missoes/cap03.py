TITULO = "Naive Bayes: um filtro de spam testado"
MISSAO = (
    "A caixa de entrada dos restaurantes parceiros está cheia de spam (\"ganhe prêmio grátis, clique agora\"). O "
    "capítulo 4 constrói um **classificador bayesiano ingênuo** a partir do teorema de Bayes. Você vai escrever:\n"
    "- os testes das **probabilidades** (somam 1, a pseudocontagem evita zero);\n"
    "- o classificador do zero, com **logaritmos** para não estourar a precisão;\n"
    "- a avaliação com o **limiar** que controla os falsos positivos, porque um e-mail legítimo perdido é pior que um "
    "spam que passa."
)
ENTREGA = "o módulo `PKG/bayes.py` (Naive Bayes multinomial com pseudocontagem e log) com testes, e a curva de limiar do filtro."
LEITURA = [("Inverse Conditional Probability (aka Bayes' Theorem)", 60), ("Naive Bayesian Classifier", 61), ("Pseudocount", 63), ("Spam Filter", 64)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "`P(spam | palavras) ∝ P(spam) × Π P(palavra | spam)`.\n"
     "- **Ingênuo** porque supõe as palavras independentes. Está errado, mas funciona bem.\n"
     "- **Pseudocontagem** (suavização de Laplace) soma 1 a cada contagem, para uma palavra nunca vista não zerar o "
     "produto.\n"
     "- Some **logaritmos** em vez de multiplicar probabilidades minúsculas."),

    ("arquivo",
     "**Vermelho.** Escreva os testes:\n"
     "- as probabilidades de `prever_proba` somam 1;\n"
     "- uma palavra nunca vista não zera nada (o resultado é finito e entre 0 e 1);\n"
     "- num conjunto mínimo (\"grátis prêmio\" é spam, \"pedido entrega\" não é), \"grátis\" é classificado como "
     "spam;\n"
     "- o **prior** importa: com 99% de spam no treino e uma frase neutra, a previsão é spam;\n"
     "- e-mails 1.000 palavras longos não dão `nan` (o log funciona).",
     "test_bayes.py",
     r'''import numpy as np

from PKG.bayes import NaiveBayes

TEXTOS = ["grátis prêmio", "ganhe grátis", "pedido entrega", "cardápio pedido"]
ROTULOS = [1, 1, 0, 0]


def test_probabilidades_somam_um():
    p = NaiveBayes().fit(TEXTOS, ROTULOS).prever_proba(["grátis pedido"])
    assert np.allclose(p.sum(1), 1)


def test_palavra_nova_nao_zera():
    p = NaiveBayes().fit(TEXTOS, ROTULOS).prever_proba(["xablau"])
    assert np.all(np.isfinite(p)) and np.all((p > 0) & (p < 1))


def test_gratis_e_spam():
    assert NaiveBayes().fit(TEXTOS, ROTULOS).prever(["grátis"])[0] == 1


def test_prior_importa():
    textos = ["olá equipe"] * 99 + ["olá equipe"]
    rotulos = [1] * 99 + [0]
    assert NaiveBayes().fit(textos, rotulos).prever(["olá"])[0] == 1


def test_texto_longo_sem_nan():
    p = NaiveBayes().fit(TEXTOS, ROTULOS).prever_proba(["grátis " * 1000])
    assert not np.isnan(p).any()'''),

    ("tarefa", "**Rode e veja falhar.**", r'''rodar_testes("PKG/test_bayes.py")'''),

    ("arquivo",
     "**Verde.** Escreva `bayes.py` com a classe `NaiveBayes(alfa=1.0)`:\n"
     "- `fit(textos, rotulos)`: conta as palavras por classe, guarda o log do prior e o log de "
     "`(contagem + alfa) / (total + alfa × vocabulário)`;\n"
     "- `prever_proba(textos)`: soma os logs (palavra fora do vocabulário é ignorada) e normaliza com o truque "
     "`exp(x - max)`;\n"
     "- `prever(textos, limiar=.5)`: classe 1 quando a probabilidade da classe 1 passa do limiar.",
     "bayes.py",
     r'''"""Naive Bayes multinomial, do zero."""
from collections import Counter

import numpy as np


class NaiveBayes:
    def __init__(self, alfa=1.0):
        self.alfa = alfa

    def fit(self, textos, rotulos):
        rotulos = np.asarray(rotulos)
        self.classes = np.unique(rotulos)
        contagens = {c: Counter() for c in self.classes}
        for t, c in zip(textos, rotulos):
            contagens[c].update(t.split())
        self.vocab = sorted(set().union(*contagens.values()))
        self.indice = {p: i for i, p in enumerate(self.vocab)}
        V = len(self.vocab)
        self.log_prior = np.log(np.array([np.mean(rotulos == c) for c in self.classes]))
        self.log_verossim = np.zeros((len(self.classes), V))
        for k, c in enumerate(self.classes):
            n = np.array([contagens[c][p] for p in self.vocab], float)
            self.log_verossim[k] = np.log((n + self.alfa) / (n.sum() + self.alfa * V))
        return self

    def prever_proba(self, textos):
        saida = []
        for t in textos:
            ids = [self.indice[p] for p in t.split() if p in self.indice]
            x = self.log_prior + self.log_verossim[:, ids].sum(1)
            e = np.exp(x - x.max())
            saida.append(e / e.sum())
        return np.array(saida)

    def prever(self, textos, limiar=.5):
        return (self.prever_proba(textos)[:, -1] >= limiar).astype(int)'''),

    ("tarefa", "**Verde.**", r'''assert rodar_testes("PKG/test_bayes.py") == 0'''),

    ("tarefa",
     "**O filtro de verdade.** Treine com 2.250 e-mails e teste nos 750 restantes. Para os limiares 0,5, 0,9, 0,99 e "
     "0,999, mostre os falsos positivos (legítimos jogados no spam) e os falsos negativos. Compare com o "
     "`MultinomialNB` do scikit-learn no limiar 0,5.",
     r'''from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from PKG.bayes import NaiveBayes
df = emails(); tr, te = df.iloc[:2250], df.iloc[2250:]
nb = NaiveBayes().fit(tr.texto, tr.spam); p = nb.prever_proba(te.texto)[:, 1]
for lim in [.5, .9, .99, .999]:
    prev = p >= lim
    print(f"limiar {lim:<6} falsos positivos {int((prev & (te.spam == 0)).sum()):>3} | falsos negativos {int((~prev & (te.spam == 1)).sum()):>3}")
vec = CountVectorizer(token_pattern=r"\S+"); sk = MultinomialNB().fit(vec.fit_transform(tr.texto), tr.spam)
print("concorda com o scikit-learn:", np.mean(sk.predict(vec.transform(te.texto)) == nb.prever(te.texto)))'''),

    ("tarefa",
     "**As palavras que mais pesam.** Mostre as 8 palavras com a maior razão `log P(palavra | spam) - "
     "log P(palavra | legítimo)` e as 8 com a menor. Elas batem com o que você esperaria?",
     r'''razao = pd.Series(nb.log_verossim[1] - nb.log_verossim[0], index=nb.vocab).sort_values()
print("mais spam:", razao.tail(8).index.tolist()); print("mais legítimo:", razao.head(8).index.tolist())'''),
]

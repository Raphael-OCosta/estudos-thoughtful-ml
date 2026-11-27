TITULO = "Modelos ocultos de Markov: etiquetar palavras"
MISSAO = (
    "O Rango Testado quer entender as mensagens de suporte, e o primeiro passo é saber a **classe gramatical** de "
    "cada palavra. \"entrega\" pode ser substantivo (\"a entrega atrasou\") ou verbo (\"o motoboy entrega\"). O "
    "capítulo 6 resolve isso com um **HMM**: as etiquetas são estados escondidos e as palavras são as emissões. Você "
    "vai escrever, com testes:\n"
    "- a **estimativa** das probabilidades de transição e emissão a partir de frases etiquetadas;\n"
    "- o **forward** (a probabilidade de uma frase);\n"
    "- o **Viterbi** (a sequência de etiquetas mais provável)."
)
ENTREGA = "o módulo `PKG/hmm.py` (estimação com suavização, forward e Viterbi em log) com testes, e um etiquetador que resolve a ambiguidade de \"entrega\"."
LEITURA = [("Hidden Markov Model", 104), ("Evaluation: Forward-Backward Algorithm", 104), ("The Decoding Problem Through the Viterbi Algorithm", 108),
           ("Part-of-Speech Tagging with the Brown Corpus", 109)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "- **Transição** `P(etiqueta_t | etiqueta_t-1)`: depois de DET vem SUB quase sempre.\n"
     "- **Emissão** `P(palavra | etiqueta)`.\n"
     "- **Forward:** soma sobre todos os caminhos e dá a probabilidade da frase.\n"
     "- **Viterbi:** troca a soma pelo máximo e guarda de onde veio. É programação dinâmica, `O(n × estados²)`, em "
     "vez de testar todas as combinações."),

    ("arquivo",
     "**Vermelho.** Escreva os testes:\n"
     "- cada linha das matrizes de transição e de emissão soma 1;\n"
     "- numa frase sem ambiguidade (\"o cliente pediu uma pizza\"), o Viterbi devolve DET SUB VERB DET SUB;\n"
     "- \"entrega\" depois de \"a\" é SUB e depois de \"o entregador\" é VERB;\n"
     "- a probabilidade forward de uma frase gramatical é maior que a da mesma frase embaralhada;\n"
     "- o Viterbi bate com a **força bruta** (testar todas as sequências) numa frase curta.",
     "test_hmm.py",
     r'''import itertools

import numpy as np
import pytest

from dados import frases_etiquetadas
from PKG.hmm import HMM


@pytest.fixture(scope="module")
def hmm():
    return HMM().fit(frases_etiquetadas(1500, semente=1))


def test_linhas_somam_um(hmm):
    assert np.allclose(np.exp(hmm.log_trans).sum(1), 1)
    assert np.allclose(np.exp(hmm.log_emis).sum(1), 1)


def test_frase_sem_ambiguidade(hmm):
    assert hmm.viterbi("o cliente pediu uma pizza".split()) == ["DET", "SUB", "VERB", "DET", "SUB"]


def test_entrega_substantivo_e_verbo(hmm):
    assert hmm.viterbi("a entrega".split())[1] == "SUB"
    assert hmm.viterbi("o entregador entrega".split())[2] == "VERB"


def test_forward_prefere_frase_gramatical(hmm):
    assert hmm.log_prob("o cliente pediu uma pizza".split()) > hmm.log_prob("pizza uma o pediu cliente".split())


def test_viterbi_igual_forca_bruta(hmm):
    frase = "a entrega recebeu".split()
    melhor = max(itertools.product(hmm.estados, repeat=len(frase)), key=lambda s: hmm.log_conjunta(frase, s))
    assert hmm.viterbi(frase) == list(melhor)'''),

    ("tarefa", "**Rode e veja falhar.**", r'''rodar_testes("PKG/test_hmm.py")'''),

    ("arquivo",
     "**Verde.** Escreva `hmm.py` com a classe `HMM(alfa=0.1)`:\n"
     "- `fit(frases)`: conta o início, as transições e as emissões, suaviza com `alfa` e guarda os logs. Inclua o "
     "token `<UNK>` no vocabulário;\n"
     "- `log_conjunta(palavras, etiquetas)`;\n"
     "- `log_prob(palavras)`: o forward em log (`logsumexp`);\n"
     "- `viterbi(palavras)`.",
     "hmm.py",
     r'''"""Modelo oculto de Markov para etiquetagem, em log."""
from collections import Counter

import numpy as np


def _logsumexp(a, eixo=None):
    m = np.max(a, axis=eixo, keepdims=True)
    return np.squeeze(m, axis=eixo) + np.log(np.sum(np.exp(a - m), axis=eixo))


class HMM:
    def __init__(self, alfa=0.1):
        self.alfa = alfa

    def fit(self, frases):
        self.estados = sorted({e for f in frases for _, e in f})
        self.vocab = sorted({p for f in frases for p, _ in f}) + ["<UNK>"]
        ie, iv = {e: i for i, e in enumerate(self.estados)}, {p: i for i, p in enumerate(self.vocab)}
        S, V = len(self.estados), len(self.vocab)
        ini, trans, emis = np.full(S, self.alfa), np.full((S, S), self.alfa), np.full((S, V), self.alfa)
        for f in frases:
            ini[ie[f[0][1]]] += 1
            for (p, e) in f:
                emis[ie[e], iv[p]] += 1
            for (_, a), (_, b) in zip(f, f[1:]):
                trans[ie[a], ie[b]] += 1
        self.log_ini = np.log(ini / ini.sum())
        self.log_trans = np.log(trans / trans.sum(1, keepdims=True))
        self.log_emis = np.log(emis / emis.sum(1, keepdims=True))
        self._ie, self._iv = ie, iv
        return self

    def _ids(self, palavras):
        return [self._iv.get(p, self._iv["<UNK>"]) for p in palavras]

    def log_conjunta(self, palavras, etiquetas):
        ids, es = self._ids(palavras), [self._ie[e] for e in etiquetas]
        lp = self.log_ini[es[0]] + self.log_emis[es[0], ids[0]]
        for t in range(1, len(ids)):
            lp += self.log_trans[es[t - 1], es[t]] + self.log_emis[es[t], ids[t]]
        return float(lp)

    def log_prob(self, palavras):
        ids = self._ids(palavras)
        alfa = self.log_ini + self.log_emis[:, ids[0]]
        for o in ids[1:]:
            alfa = _logsumexp(alfa[:, None] + self.log_trans, eixo=0) + self.log_emis[:, o]
        return float(_logsumexp(alfa))

    def viterbi(self, palavras):
        ids = self._ids(palavras)
        delta = self.log_ini + self.log_emis[:, ids[0]]
        volta = []
        for o in ids[1:]:
            cand = delta[:, None] + self.log_trans
            volta.append(cand.argmax(0))
            delta = cand.max(0) + self.log_emis[:, o]
        caminho = [int(delta.argmax())]
        for v in reversed(volta):
            caminho.append(int(v[caminho[-1]]))
        return [self.estados[i] for i in reversed(caminho)]'''),

    ("tarefa", "**Verde.**", r'''assert rodar_testes("PKG/test_hmm.py") == 0'''),

    ("tarefa",
     "**Avaliar o etiquetador.** Treine com 1.500 frases e avalie em 500 novas. Compare o acerto por palavra do "
     "Viterbi com a linha de base \"etiqueta mais comum de cada palavra\". Mostre o acerto **só na palavra "
     "\"entrega\"**, onde está a ambiguidade.",
     r'''from collections import Counter, defaultdict
from PKG.hmm import HMM
treino, teste = frases_etiquetadas(1500, semente=1), frases_etiquetadas(500, semente=2)
hmm = HMM().fit(treino)
mais_comum = defaultdict(Counter)
for f in treino:
    for p, e in f:
        mais_comum[p][e] += 1
acertos = {"viterbi": [], "mais comum": []}; entrega = {"viterbi": [], "mais comum": []}
for f in teste:
    palavras, certas = zip(*f); prev = hmm.viterbi(list(palavras))
    for p, c, v in zip(palavras, certas, prev):
        m = mais_comum[p].most_common(1)[0][0]
        acertos["viterbi"].append(v == c); acertos["mais comum"].append(m == c)
        if p == "entrega":
            entrega["viterbi"].append(v == c); entrega["mais comum"].append(m == c)
print({k: round(float(np.mean(v)), 3) for k, v in acertos.items()}, "| só 'entrega':", {k: round(float(np.mean(v)), 3) for k, v in entrega.items()})'''),

    ("tarefa",
     "**Ver a matriz.** Mostre a matriz de transição como DataFrame (probabilidades, 2 casas). Quais transições são "
     "quase impossíveis? Etiquete duas frases suas, uma com \"entrega\" como verbo.",
     r'''display(pd.DataFrame(np.exp(hmm.log_trans), index=hmm.estados, columns=hmm.estados).round(2))
for frase in ["a cozinheira entrega a salada quente", "a entrega chegou fria"]:
    print(list(zip(frase.split(), hmm.viterbi(frase.split()))))'''),
]

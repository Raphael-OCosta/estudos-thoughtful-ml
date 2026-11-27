TITULO = "Árvores de decisão e florestas: o cogumelo venenoso"
MISSAO = (
    "O Rango lançou uma linha de pratos com cogumelos, e o controle de qualidade precisa de uma regra que se "
    "**explique**. O capítulo 5 constrói **árvores de decisão** escolhendo, a cada nó, a pergunta que mais reduz a "
    "impureza, e depois as **florestas aleatórias**. Você vai:\n"
    "- testar e escrever a **entropia** e o **ganho de informação**;\n"
    "- montar uma árvore pequena do zero sobre atributos categóricos;\n"
    "- **podar** a árvore pela profundidade;\n"
    "- comparar com a floresta."
)
ENTREGA = "o módulo `PKG/arvore.py` (entropia, ganho de informação e árvore ID3 com poda) com testes, e as regras do cogumelo venenoso."
LEITURA = [("Chapter 5. Decision Trees and Random Forests", 81), ("Finding an Optimal Switch Point", 84), ("Pruning Trees", 87)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "- **Entropia** `H = -Σ p log2 p`: zero num grupo puro e 1 numa divisão 50/50 entre duas classes.\n"
     "- **Ganho de informação:** a entropia do pai menos a média ponderada da entropia dos filhos.\n"
     "- A árvore escolhe o atributo de **maior ganho**, divide e repete. A **poda** limita a profundidade para não "
     "decorar o ruído."),

    ("arquivo",
     "**Vermelho.** Escreva os testes:\n"
     "- entropia de `[1,1,1]` é 0 e de `[0,1]` é 1;\n"
     "- o ganho de um atributo que separa perfeitamente é igual à entropia do pai;\n"
     "- o ganho de um atributo constante é 0;\n"
     "- a árvore com `profundidade=1` tem só uma pergunta;\n"
     "- a árvore acerta 100% num conjunto que segue uma regra limpa.",
     "test_arvore.py",
     r'''import pandas as pd
import pytest

from PKG.arvore import entropia, ganho, Arvore


def test_entropia_pura_e_meio_a_meio():
    assert entropia(pd.Series([1, 1, 1])) == pytest.approx(0)
    assert entropia(pd.Series([0, 1])) == pytest.approx(1)


@pytest.fixture
def limpo():
    return pd.DataFrame({"cor": ["a", "a", "b", "b"] * 5, "fixo": ["x"] * 20, "alvo": [1, 1, 0, 0] * 5})


def test_ganho_perfeito_e_a_entropia_do_pai(limpo):
    assert ganho(limpo, "cor", "alvo") == pytest.approx(entropia(limpo.alvo))


def test_ganho_de_constante_e_zero(limpo):
    assert ganho(limpo, "fixo", "alvo") == pytest.approx(0)


def test_profundidade_um_tem_uma_pergunta(limpo):
    a = Arvore(profundidade=1).fit(limpo, "alvo")
    assert len(a.regras()) <= 2


def test_acerta_regra_limpa(limpo):
    a = Arvore().fit(limpo, "alvo")
    assert (a.prever(limpo) == limpo.alvo).all()'''),

    ("tarefa", "**Rode e veja falhar.**", r'''rodar_testes("PKG/test_arvore.py")'''),

    ("arquivo",
     "**Verde.** Escreva `arvore.py` com:\n"
     "- `entropia(s)` e `ganho(df, atributo, alvo)`;\n"
     "- a classe `Arvore(profundidade=None, minimo=5)`, um ID3 categórico: `fit(df, alvo)` constrói nós como "
     "dicionários `{atributo, filhos, maioria}`; `prever(df)` desce pela árvore (valor desconhecido usa a maioria "
     "do nó); `regras()` lista os caminhos como texto (\"odor=podre → 1\").",
     "arvore.py",
     r'''"""Árvore de decisão ID3 para atributos categóricos."""
import numpy as np
import pandas as pd


def entropia(s):
    p = s.value_counts(normalize=True).to_numpy()
    return float(-(p * np.log2(p)).sum())


def ganho(df, atributo, alvo):
    filhos = sum(len(g) / len(df) * entropia(g[alvo]) for _, g in df.groupby(atributo))
    return entropia(df[alvo]) - filhos


class Arvore:
    def __init__(self, profundidade=None, minimo=5):
        self.profundidade, self.minimo = profundidade, minimo

    def _construir(self, df, atributos, nivel):
        maioria = df[self.alvo].mode()[0]
        if (df[self.alvo].nunique() == 1 or not atributos or len(df) < self.minimo
                or (self.profundidade is not None and nivel >= self.profundidade)):
            return {"maioria": maioria}
        melhor = max(atributos, key=lambda a: ganho(df, a, self.alvo))
        if ganho(df, melhor, self.alvo) <= 1e-12:
            return {"maioria": maioria}
        resto = [a for a in atributos if a != melhor]
        return {"atributo": melhor, "maioria": maioria,
                "filhos": {v: self._construir(g, resto, nivel + 1) for v, g in df.groupby(melhor)}}

    def fit(self, df, alvo):
        self.alvo = alvo
        self.raiz = self._construir(df, [c for c in df.columns if c != alvo], 0)
        return self

    def _prever_um(self, linha):
        no = self.raiz
        while "atributo" in no:
            filho = no["filhos"].get(linha[no["atributo"]])
            if filho is None:
                break
            no = filho
        return no["maioria"]

    def prever(self, df):
        return pd.Series([self._prever_um(l) for _, l in df.iterrows()], index=df.index)

    def regras(self, no=None, caminho=()):
        no = no or self.raiz
        if "atributo" not in no:
            return [" e ".join(caminho) + f" → {no['maioria']}" if caminho else f"sempre → {no['maioria']}"]
        saida = []
        for v, filho in no["filhos"].items():
            saida += self.regras(filho, caminho + (f"{no['atributo']}={v}",))
        return saida'''),

    ("tarefa", "**Verde.**", r'''assert rodar_testes("PKG/test_arvore.py") == 0'''),

    ("tarefa",
     "**Os cogumelos.** Com 3.000 cogumelos de treino e 1.000 de teste, mostre o ganho de informação de cada "
     "atributo na raiz e treine árvores com profundidade 1, 2, 3 e sem limite. Mostre o acerto no teste e o número "
     "de regras.",
     r'''from PKG.arvore import entropia, ganho, Arvore
df = cogumelos(); tr, te = df.iloc[:3000], df.iloc[3000:]
print({a: round(ganho(tr, a, "venenoso"), 3) for a in tr.columns if a != "venenoso"})
for prof in [1, 2, 3, None]:
    a = Arvore(profundidade=prof).fit(tr, "venenoso")
    print(f"profundidade {prof}: acerto {np.mean(a.prever(te) == te.venenoso):.3f} | regras {len(a.regras())}")
arv = Arvore(profundidade=3).fit(tr, "venenoso")'''),

    ("tarefa",
     "**Regras legíveis e floresta.** Mostre as regras da árvore de profundidade 3 que levam a \"venenoso = 1\". "
     "Depois compare com uma `RandomForestClassifier(200)` do scikit-learn sobre os atributos em one-hot. A floresta "
     "ganha em acerto, mas o que se perde?",
     r'''for r_ in arv.regras():
    if r_.endswith("→ 1"):
        print(r_)
from sklearn.ensemble import RandomForestClassifier
Xtr = pd.get_dummies(tr.drop(columns="venenoso"), dtype=int); Xte = pd.get_dummies(te.drop(columns="venenoso"), dtype=int).reindex(columns=Xtr.columns, fill_value=0)
rf = RandomForestClassifier(200, random_state=0).fit(Xtr, tr.venenoso)
print("floresta:", round(rf.score(Xte, te.venenoso), 3), "| árvore prof. 3:", round(float(np.mean(arv.prever(te) == te.venenoso)), 3))'''),
]

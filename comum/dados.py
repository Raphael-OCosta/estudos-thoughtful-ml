"""Dados fictícios da trilha Thoughtful Machine Learning (Rango Testado) e o executor de testes.

Tudo é gerado na hora, sem download:
- imoveis(): apartamentos em Curitiba com localização, área, quartos e preço (KNN);
- emails(): mensagens de restaurantes parceiros, spam ou legítimas (Naive Bayes);
- cogumelos(): atributos categóricos e se o cogumelo é venenoso (árvores de decisão);
- frases_etiquetadas(): frases curtas com a classe gramatical de cada palavra (HMM);
- avaliacoes(): avaliações de restaurantes com sentimento (SVM);
- frases_idiomas(): frases em português, inglês e espanhol (redes neurais);
- clientes(): comportamento de clientes com grupos escondidos (clustering).
"""
import subprocess
import sys

import numpy as np
import pandas as pd


def rodar_testes(arquivo, *opcoes):
    """Roda o pytest num arquivo de testes do seu pacote (caminho a partir da raiz) e mostra o resultado."""
    import os
    raiz = os.path.abspath("..")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([os.path.join(raiz, "comum"), raiz]), "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", arquivo, *opcoes],
                       cwd=raiz, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    linhas = (r.stdout + r.stderr).strip().splitlines()
    print("\n".join(linhas[-25:]))
    return r.returncode


BAIRROS = {"Batel": (-25.4428, -49.2900, 1.45), "Centro": (-25.4284, -49.2733, 1.15), "Água Verde": (-25.4500, -49.2810, 1.25),
           "Cabral": (-25.4070, -49.2560, 1.20), "Boqueirão": (-25.5020, -49.2380, .80), "CIC": (-25.4900, -49.3400, .70),
           "Sítio Cercado": (-25.5420, -49.2700, .65), "Santa Felicidade": (-25.4000, -49.3300, 1.05)}


def imoveis(n=1500, semente=0):
    r = np.random.default_rng(semente)
    nomes = list(BAIRROS)
    b = r.choice(nomes, n, p=[.12, .12, .14, .12, .14, .12, .12, .12])
    lat = np.array([BAIRROS[k][0] for k in b]) + r.normal(0, .008, n)
    lon = np.array([BAIRROS[k][1] for k in b]) + r.normal(0, .008, n)
    area = np.round(r.gamma(6, 12, n) + 25)
    quartos = np.clip(np.round(area / 35 + r.normal(0, .6, n)), 1, 5).astype(int)
    fator = np.array([BAIRROS[k][2] for k in b])
    preco = np.round((area * 7200 * fator + quartos * 15000) * r.lognormal(0, .12, n), -3)
    return pd.DataFrame({"bairro": b, "lat": lat.round(5), "lon": lon.round(5), "area_m2": area, "quartos": quartos, "preco": preco})


_SPAM = ["ganhe", "grátis", "prêmio", "clique", "urgente", "promoção", "dinheiro", "oferta", "agora", "exclusivo", "bônus", "link", "sorteio", "cartão"]
_HAM = ["pedido", "cardápio", "entrega", "reunião", "fatura", "horário", "estoque", "cozinha", "motoboy", "relatório", "ingredientes", "contrato", "mesa", "nota"]
_COMUNS = ["olá", "equipe", "hoje", "amanhã", "obrigado", "por", "favor", "o", "a", "de", "para", "com", "seu", "nosso"]


def emails(n=3000, frac_spam=.35, semente=0):
    r = np.random.default_rng(semente)
    textos, rotulos = [], []
    for _ in range(n):
        spam = r.random() < frac_spam
        k = r.integers(6, 14)
        prop = .45 if spam else .4
        palavras = []
        for _ in range(k):
            u = r.random()
            if u < prop:
                palavras.append(r.choice(_SPAM if spam else _HAM))
            elif u < prop + .08:
                palavras.append(r.choice(_HAM if spam else _SPAM))
            else:
                palavras.append(r.choice(_COMUNS))
        textos.append(" ".join(palavras))
        rotulos.append(int(spam))
    return pd.DataFrame({"texto": textos, "spam": rotulos})


def cogumelos(n=4000, semente=0):
    r = np.random.default_rng(semente)
    df = pd.DataFrame({
        "odor": r.choice(["nenhum", "amêndoa", "anis", "podre", "peixe", "picante"], n, p=[.4, .12, .12, .14, .11, .11]),
        "cor_chapeu": r.choice(["marrom", "branco", "vermelho", "amarelo", "cinza"], n),
        "anel": r.choice(["nenhum", "um", "dois"], n, p=[.2, .65, .15]),
        "habitat": r.choice(["floresta", "pasto", "urbano", "folhas"], n),
        "esporos": r.choice(["preto", "marrom", "branco", "verde"], n, p=[.3, .3, .3, .1]),
    })
    venenoso = (df.odor.isin(["podre", "peixe", "picante"]) | ((df.odor == "nenhum") & (df.esporos == "verde"))
                | ((df.odor == "nenhum") & (df.anel == "nenhum") & (df.habitat == "urbano")))
    troca = r.random(n) < .01
    df["venenoso"] = (venenoso ^ troca).astype(int)
    return df


_LEXICO = {"DET": ["o", "a", "um", "uma"], "SUB": ["cliente", "pizza", "entregador", "pedido", "restaurante", "cozinheira", "app", "salada"],
           "VERB": ["pediu", "entregou", "preparou", "cancelou", "avaliou", "recebeu", "esqueceu"],
           "ADJ": ["quente", "fria", "rápido", "grande", "nova", "atrasado"], "PREP": ["com", "para", "sem"],
           "ADV": ["ontem", "hoje", "cedo", "tarde"]}
_AMBIGUAS = {"entrega": ("SUB", "VERB"), "pede": ("VERB", "SUB")}
_REGRAS = [["DET", "SUB", "VERB", "DET", "SUB"], ["DET", "SUB", "VERB", "DET", "SUB", "ADJ"],
           ["DET", "SUB", "ADJ", "VERB", "DET", "SUB", "ADV"], ["DET", "SUB", "VERB", "DET", "SUB", "PREP", "DET", "SUB"],
           ["DET", "SUB", "VERB", "ADV"]]


def frases_etiquetadas(n=2000, semente=0):
    """Lista de frases; cada frase é uma lista de pares (palavra, etiqueta). "entrega" pode ser substantivo ou verbo."""
    r = np.random.default_rng(semente)
    frases = []
    for _ in range(n):
        regra = _REGRAS[r.integers(len(_REGRAS))]
        frase = []
        for et in regra:
            if et in ("SUB", "VERB") and r.random() < .12:
                frase.append(("entrega", et))
            else:
                frase.append((str(r.choice(_LEXICO[et])), et))
        frases.append(frase)
    return frases


POSITIVOS = ["boa", "saborosa", "quente", "caprichada", "deliciosa", "rápida", "perfeita", "ótima", "fresca", "honesta"]
NEGATIVOS = ["fria", "sem graça", "atrasada", "salgada", "ruim", "péssima", "murcha", "gordurosa", "cara", "errada"]
ASSUNTOS = ["a comida", "a pizza", "a entrega", "a marmita", "a sobremesa", "a porção", "a salada", "a lasanha"]


def avaliacoes(n=6000, semente=0, restaurantes=40):
    r = np.random.default_rng(semente)
    qualidade = r.beta(4, 2, restaurantes)
    linhas = []
    for _ in range(n):
        rest = int(r.integers(restaurantes))
        pos = r.random() < qualidade[rest]
        adj = r.choice(POSITIVOS if pos else NEGATIVOS)
        neg = r.random() < .2
        texto = f"{r.choice(ASSUNTOS)} {'não ' if neg else ''}estava {adj}"
        if r.random() < .3:
            texto = texto.upper() if r.random() < .5 else texto + "!!!"
        linhas.append((rest, texto, int(pos != neg)))
    return pd.DataFrame(linhas, columns=["restaurante", "texto", "positiva"])


_IDIOMAS = {
    "pt": "o cliente pediu uma pizza grande e a entrega chegou rápido com o refrigerante gelado então ele ficou muito feliz não "
          "queria esperar mais porque estava com fome e o restaurante fica perto da casa dele",
    "en": "the customer ordered a large pizza and the delivery arrived quickly with the cold soda so he was very happy he did "
          "not want to wait longer because he was hungry and the restaurant is near his house",
    "es": "el cliente pidió una pizza grande y la entrega llegó rápido con el refresco frío entonces quedó muy feliz no quería "
          "esperar más porque tenía hambre y el restaurante queda cerca de su casa",
}


def frases_idiomas(n=1500, semente=0):
    r = np.random.default_rng(semente)
    linhas = []
    for _ in range(n):
        lang = str(r.choice(list(_IDIOMAS)))
        palavras = _IDIOMAS[lang].split()
        k = int(r.integers(3, 9))
        i = int(r.integers(0, len(palavras) - k))
        linhas.append((" ".join(palavras[i:i + k]), lang))
    return pd.DataFrame(linhas, columns=["frase", "idioma"])


def clientes(n=1200, semente=0):
    """Clientes com três grupos escondidos (econômico, família, noturno) e a coluna `grupo_real` para conferência."""
    r = np.random.default_rng(semente)
    g = r.choice(3, n, p=[.45, .35, .2])
    centros = np.array([[3, 35, 13, .2], [6, 120, 19, .6], [9, 60, 23, .3]])
    escala = np.array([[1, 10, 1.2, .1], [1.5, 25, 1, .15], [2, 15, .8, .1]])
    X = centros[g] + r.normal(size=(n, 4)) * escala[g]
    df = pd.DataFrame(X, columns=["pedidos_mes", "ticket_medio", "hora_media", "frac_fim_semana"]).round(2)
    df["frac_fim_semana"] = df.frac_fim_semana.clip(0, 1)
    df["grupo_real"] = np.array(["econômico", "família", "noturno"])[g]
    return df

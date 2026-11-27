TITULO = "Software provavelmente aproximadamente correto"
MISSAO = (
    "Você entrou no time do **Rango Testado**, onde nenhum modelo vai para produção sem testes. O livro de Kirk "
    "defende que ML é software e merece o mesmo cuidado: **TDD** (teste antes do código), código simples, refatoração "
    "com rede de segurança. Mas ML também é \"provavelmente aproximadamente correto\": não dá para testar que cada "
    "previsão está certa, só que o sistema se comporta bem **na maioria** dos casos. Nesta missão você:\n"
    "- pratica o ciclo **vermelho → verde → refatorar** numa função de frete;\n"
    "- escreve os primeiros **testes de ML**: determinismo, ganho sobre a linha de base e validação dos dados."
)
ENTREGA = "os módulos `PKG/frete.py` e `PKG/qualidade.py`, cada um com o seu arquivo de testes passando no pytest."
LEITURA = [("Writing Software Right", 16), ("Writing the Right Software", 20), ("Chapter 2. A Quick Introduction to Machine Learning", 29)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "O ciclo do TDD:\n"
     "1. **Vermelho:** escreva um teste pequeno que falha.\n"
     "2. **Verde:** escreva o mínimo de código para ele passar.\n"
     "3. **Refatorar:** melhore o código com os testes garantindo que nada quebrou.\n\n"
     "Em ML, os testes verificam **propriedades**: a saída tem a forma certa, a mesma semente dá o mesmo resultado, "
     "o modelo ganha de uma regra boba e os dados de entrada respeitam o esquema.\n\n"
     "Nesta trilha, `rodar_testes(\"PKG/test_x.py\")` roda o pytest e mostra o resultado."),

    ("arquivo",
     "**Vermelho: os testes do frete.** A regra de negócio: frete de R$ 5 até 3 km; acima disso, mais R$ 1,50 por km "
     "adicional; pedidos acima de R$ 100 têm frete grátis; distância negativa é erro (`ValueError`). Escreva os "
     "testes **antes** do código, em `test_frete.py`.",
     "test_frete.py",
     r'''import pytest

from PKG.frete import frete


def test_ate_3km_custa_5():
    assert frete(2.0, 40) == 5.0


def test_cobra_1_50_por_km_adicional():
    assert frete(5.0, 40) == pytest.approx(8.0)


def test_pedido_grande_tem_frete_gratis():
    assert frete(12.0, 150) == 0.0


def test_distancia_negativa_e_erro():
    with pytest.raises(ValueError):
        frete(-1, 40)'''),

    ("tarefa",
     "**Rode e veja falhar.** Rode `rodar_testes(\"PKG/test_frete.py\")`. Ainda não existe `frete.py`: o pytest "
     "acusa erro de importação. Esse é o vermelho.",
     r'''rodar_testes("PKG/test_frete.py")'''),

    ("arquivo",
     "**Verde.** Escreva `frete.py` com o mínimo para os 4 testes passarem.",
     "frete.py",
     r'''"""Regra de frete do Rango."""


def frete(km, valor_pedido):
    if km < 0:
        raise ValueError("distância negativa")
    if valor_pedido > 100:
        return 0.0
    return 5.0 + max(0.0, km - 3) * 1.5'''),

    ("tarefa",
     "**Rode de novo.** Agora tudo deve passar.",
     r'''assert rodar_testes("PKG/test_frete.py") == 0'''),

    ("arquivo",
     "**Testes de ML.** Escreva `test_qualidade.py` para um modelo que prevê o preço de imóveis:\n"
     "- `validar(df)` recusa preço não positivo e área fora de 15 a 1.000 m²;\n"
     "- `treinar(df, semente)` com a mesma semente dá as mesmas previsões;\n"
     "- o modelo tem erro absoluto médio **menor** que a linha de base \"mediana do bairro\".",
     "test_qualidade.py",
     r'''import numpy as np
import pytest

from dados import imoveis
from PKG.qualidade import validar, treinar, erro_medio, linha_de_base


@pytest.fixture(scope="module")
def dados():
    df = imoveis(800, semente=1)
    return df.iloc[:600], df.iloc[600:]


def test_validar_recusa_preco_nao_positivo(dados):
    ruim = dados[0].copy()
    ruim.loc[ruim.index[0], "preco"] = 0
    with pytest.raises(ValueError):
        validar(ruim)


def test_validar_recusa_area_absurda(dados):
    ruim = dados[0].copy()
    ruim.loc[ruim.index[0], "area_m2"] = 5000
    with pytest.raises(ValueError):
        validar(ruim)


def test_mesma_semente_mesmo_resultado(dados):
    tr, te = dados
    assert np.allclose(treinar(tr, 0).predict(te[["lat", "lon", "area_m2", "quartos"]]),
                       treinar(tr, 0).predict(te[["lat", "lon", "area_m2", "quartos"]]))


def test_modelo_ganha_da_linha_de_base(dados):
    tr, te = dados
    modelo = treinar(tr, 0)
    assert erro_medio(modelo, te) < linha_de_base(tr, te)'''),

    ("arquivo",
     "**Faça passar.** Escreva `qualidade.py` com `validar`, `treinar` (um `RandomForestRegressor(100, "
     "random_state=semente)` sobre lat, lon, área e quartos), `erro_medio(modelo, te)` e `linha_de_base(tr, te)` "
     "(o MAE da mediana do preço por bairro).",
     "qualidade.py",
     r'''"""Validação de dados, treino reprodutível e linha de base."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor

COLUNAS = ["lat", "lon", "area_m2", "quartos"]


def validar(df):
    if (df.preco <= 0).any():
        raise ValueError("preço não positivo")
    if (~df.area_m2.between(15, 1000)).any():
        raise ValueError("área fora do intervalo")
    return df


def treinar(df, semente=0):
    validar(df)
    return RandomForestRegressor(100, random_state=semente, n_jobs=-1).fit(df[COLUNAS], df.preco)


def erro_medio(modelo, te):
    return float(np.mean(np.abs(modelo.predict(te[COLUNAS]) - te.preco)))


def linha_de_base(tr, te):
    mediana = tr.groupby("bairro").preco.median()
    return float(np.mean(np.abs(te.bairro.map(mediana).fillna(tr.preco.median()) - te.preco)))'''),

    ("tarefa",
     "**Verde e números.** Rode os testes de qualidade. Depois mostre os dois erros (modelo e linha de base) para "
     "ter ideia da folga.",
     r'''assert rodar_testes("PKG/test_qualidade.py") == 0
from PKG.qualidade import treinar, erro_medio, linha_de_base
df = imoveis(800, semente=1); tr, te = df.iloc[:600], df.iloc[600:]
print(f"modelo: R$ {erro_medio(treinar(tr), te):,.0f} | linha de base: R$ {linha_de_base(tr, te):,.0f}")'''),
]

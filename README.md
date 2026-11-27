# Estudos — *Thoughtful Machine Learning with Python* (Matthew Kirk) · trilha prática com TDD

> **A melhor forma de estudar um livro técnico é ler e praticar ao mesmo tempo.**
> Aqui a prática vem primeiro. Cada capítulo é uma **missão** curta: você escreve o teste, vê falhar e só então escreve o algoritmo.

O livro trata ML como software: cada algoritmo é construído a partir de testes (TDD). Aqui o ciclo é literal. Em cada missão você escreve um `test_*.py`, roda o **pytest** de dentro do caderno (vermelho), escreve o módulo do zero (verde) e depois o usa em dados fictícios do **Rango Testado**, um app de comida.

## A trilha (54 passos)

| Cap. | Missão | Você testa e constrói |
|---|---|---|
| 1 | Software provavelmente aproximadamente correto | ciclo vermelho → verde, testes de ML (semente, linha de base, validação de dados) |
| 2 | K vizinhos mais próximos | distâncias (Haversine), KNN padronizado, escolha de K, maldição da dimensionalidade |
| 3 | Naive Bayes | filtro de spam com pseudocontagem e log, curva de limiar |
| 4 | Árvores e florestas | entropia, ganho de informação, ID3 com poda, regras legíveis |
| 5 | Modelos ocultos de Markov | estimação, forward e **Viterbi** (testado contra força bruta), etiquetagem |
| 6 | SVM | testes de **comportamento** (invariância, direção, negação), sentimento agregado com Wilson |
| 7 | Redes neurais | backprop **verificado pelo gradiente numérico**, XOR, detector de idioma |
| 8 | Clustering | k-means do zero com testes de propriedade, EM, impossibilidade de Kleinberg |
| 9 | Melhorar modelos | teste que pega **vazamento** de seleção, atributos derivados, conjuntos |

## Como usar

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-estudos.txt
.venv\Scripts\python.exe ferramentas\testar_cadernos.py   # opcional: roda o gabarito (0 erros)
```

Abra `praticar/cap01_*.ipynb` no VS Code e escolha o kernel `.venv`. O [Guia de Estudos (PDF)](Guia_de_Estudos.pdf) mostra o mapa e a rotina.

## Direitos autorais

O livro **não** está neste repositório. Use a sua própria cópia.
As missões, os cadernos, os dados fictícios, os scripts e o guia são autorais, sob licença [MIT](LICENSE).

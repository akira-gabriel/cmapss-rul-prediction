# Previsão de vida útil restante de motores de avião com o C-MAPSS

Este projeto tenta predizer quantos ciclos de operação faltam até um motor turbofan falhar utilizando machine learning, a partir das leituras dos sensores. Esse número é a **RUL** (*Remaining Useful Life* / vida útil restante).

Os dados são do C-MAPSS, simulador de motores da NASA. Os modelos usam os quatro subconjuntos juntos, com 709 motores de treino e 707 de teste. No treino, cada motor é registrado até falhar, sendo que no teste a série para antes da falha e o objetivo é prever quantos ciclos ainda restavam.

| Subconjunto | Motores de treino / teste | Condições de operação | Modos de falha |
|---|---|---|---|
| FD001 | 100 / 100 | 1 (nível do mar) | 1 |
| FD002 | 260 / 259 | 6 | 1 |
| FD003 | 100 / 100 | 1 (nível do mar) | 2 |
| FD004 | 249 / 248 | 6 | 2 |

## Resultados no teste

| Modelo | RMSE (ciclos) | Pontuação NASA | Erro médio com RUL até 30 (ciclos) |
|---|---|---|---|
| Regressão linear | 36,48 | 86129 | +29,7 |
| Random forest | 27,46 | **22760** | +7,1 |
| LSTM | **25,07** | 28755 | **+2,9** |


- **RMSE:** raiz do erro quadrático médio, contra a RUL real (sem limite), no último ciclo registrado de cada motor.
<br> <br>
$
\Large \text{RMSE} = \sqrt{\displaystyle\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}
$
&nbsp;

&nbsp;
- **Pontuação NASA:** soma de penalidades do artigo de referência. Cresce exponencialmente com o erro e pesa mais quando o modelo prevê mais vida do que resta.
<br><br>
$
\Large S = \sum_{i=1}^{N} s_i, \quad s_i = \begin{cases} 
e^{-d_i / 13} - 1, & \text{se } d_i < 0 \\ 
e^{d_i / 10} - 1, & \text{se } d_i \ge 0 
\end{cases}
$
&nbsp;

&nbsp;
- **Erro médio com RUL até 30:** média de *previsto − real* nos motores perto da falha. Positivo significa prever vida sobrando. Como é uma média, motores individuais ainda podem errar para os dois lados.
<br> <br>
$
\Large \text{Erro médio}_{\text{RUL} \le 30} = \frac{1}{|I_{30}|} \sum_{i \in I_{30}} \left( \widehat{\text{RUL}}_i - \text{RUL}_i \right)
$
&nbsp;

&nbsp;
<br> <br>
- Os números da LSTM são a média de três treinos com sementes diferentes (RMSE entre 24,79 e 25,35; pontuação NASA entre 18942 e 42916).

### Validação

RMSE médio em cinco divisões que deixam motores inteiros de fora do treino, medido contra a RUL limitada a 125, em todos os ciclos. Por isso, não é comparável diretamente com o RMSE do teste.

| Referência (sempre a média) | Regressão linear | Random forest | LSTM |
|---|---|---|---|
| 41,25 | 26,26 | 18,59 | 16,16 |

## Como foi feito

1. **Análise exploratória** ([01_EDA.ipynb](01_EDA.ipynb), feita só no FD001): dicionário de colunas, cálculo da RUL, remoção de sensores constantes ou quase constantes, comportamento dos sensores até a falha, distribuição da vida dos motores e correlação com a RUL.
2. **Modelagem** ([02_modelo_base.ipynb](02_modelo_base.ipynb)):
   - **Dados:** os arquivos dos quatro subconjuntos são concatenados, e os motores são renumerados para não repetir `unit_number`.
   - **Sensores:** 14 dos 21, escolhidos na análise do FD001. Os ajustes operacionais (`setting_*`) ficam de fora.
   - **RUL limitada a 125 ciclos** no treino. É uma escolha de modelagem: no começo da vida os sensores quase não mostram desgaste. Como consequência, os modelos nunca preveem acima de 125, e 150 dos 707 motores de teste têm RUL real maior que isso.
   - **Regressão linear e random forest** usam só o ciclo atual de cada motor.
   - **LSTM** usa os últimos 30 ciclos.

## Conclusão

A LSTM teve o menor RMSE e o menor erro médio perto da falha, mas a random forest teve a melhor pontuação NASA, e a pontuação da LSTM variou muito entre as sementes. A principal diferença da LSTM é receber uma sequência de ciclos ao invés de uma leitura isolada, o que provavelmente ajuda a captar a evolução do desgaste.

## Limitações

- Os ajustes operacionais são ignorados e os sensores não são normalizados por condição de operação, embora o FD002 e o FD004 tenham seis condições. Isso provavelmente aumenta o erro.
- As métricas são calculadas sobre os quatro subconjuntos juntos, sem separar o desempenho de cada um.
- A análise exploratória e a escolha dos sensores consideraram só o FD001.
- Os hiperparâmetros foram fixados de antemão, sem busca.
- O arquivo de referência da NASA não dá nome aos sensores. A correspondência com as grandezas físicas segue a ordem da tabela do artigo e é uma suposição.

## Como rodar

Os dados não estão no repositório. Baixe o conjunto *Turbofan Engine Degradation Simulation* (C-MAPSS), da NASA, e coloque os arquivos `train_FD00*.txt`, `test_FD00*.txt` e `RUL_FD00*.txt` (FD001 a FD004) na pasta `data/`.

Crie o ambiente e instale as dependências:

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install pandas numpy matplotlib scikit-learn ipykernel
```

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Depois, abra os notebooks e rode as células em ordem (primeiro o 01, depois o 02). O treino da LSTM é feito na CPU e leva alguns minutos.
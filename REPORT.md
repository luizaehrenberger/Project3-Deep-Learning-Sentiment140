# Deep Learning for Sentiment Analysis

Comparing Neural Architectures and Training Data Scalability

*Luiza Ehrenberger e Mariana Albuquerque | Insper | Machine Learning 1 | Project 3 | 02/12/2026*

### Resumo

Este trabalho investiga como a arquitetura, a ordem dos tokens e o volume de treinamento influenciam a classificação binária de sentimentos em tweets em inglês. Comparamos regressão logística com TF-IDF, MLP, LSTM, BiLSTM e CNN 1D, além de uma combinação lexical–neural. No Teste A, preservar a ordem elevou o macro-F1 da LSTM em 1,529 ponto percentual (IC 95%: 1,282 a 1,778). Entre 100 mil e 300 mil exemplos, a LSTM ganhou 2,32 p.p. na validação, mas o baseline lexical permaneceu competitivo. No Teste B, a combinação atingiu 82,14% de macro-F1 e obteve 205 acertos líquidos adicionais frente à BiLSTM em ensemble. A extensão convolucional mostrou que filtros de largura um permitem utilizar tokens isolados. A generalização externa variou por domínio e limiar. O retreinamento do núcleo confirmou seus principais resultados; as extensões são analisadas a partir dos registros arquivados.

### 1. Contexto e objetivos

As frases “I thought I would love the movie, but I hate it” e “I thought I would hate the movie, but I love it” têm o mesmo conjunto de palavras, mas polaridades finais diferentes. A questão é se arquiteturas que modelam a sequência obtêm vantagem mensurável e em que condições essa vantagem compensa seu custo. Investigamos também escalabilidade, padrões locais, decisões individuais, generalização e regularização.

### 2. Dados e prevenção de vazamento

O Sentiment140 contém 1.600.000 tweets de 2009, originalmente balanceados entre os rótulos 0 e 4, inferidos de emoticons. Mapeamos 0/4 para 0/1, normalizamos Unicode e caixa e substituímos links e menções. Excluímos 23.757 linhas com rótulos conflitantes e 34.953 duplicatas de mesmo rótulo, restando 1.541.290 textos (774.272 negativos; 767.018 positivos). Vocabulário e IDF foram ajustados apenas no treino. As amostras de 100 mil e 300 mil são aninhadas; as avaliações reservam autores não usados no treinamento correspondente.

| Partição | Textos | Autores | Negativos | Positivos |
| --- | --- | --- | --- | --- |
| Treino 100k | 100.000 | 76.788 | 50.186 | 49.814 |
| Treino 300k | 300.000 | 181.215 | 150.558 | 149.442 |
| Validação | 20.000 | 16.646 | 10.064 | 9.936 |
| Teste A | 32.274 | 13.217 | 16.349 | 15.925 |
| Teste B | 31.760 | 13.217 | 16.153 | 15.607 |
| Teste C (CNN) | 55.392 | 23.070 | 28.116 | 27.276 |
| Reserva de um token | 85 | 85 | 37 | 48 |

*Fonte: run.json, followup_sample_counts.json e model_scores.csv. Os treinos são sobrepostos por desenho; as contagens não devem ser somadas como uma partição única do corpus.*

## 3. Modelos, treinamento e escalabilidade

| Modelo | Representação e função experimental |
| --- | --- |
| TF-IDF + LR | Unigramas/bigramas de palavras e n-gramas de caracteres (3–5); referência lexical. |
| MLP | Média dos embeddings, camada densa ReLU e saída sigmoide; invariável à permutação dos tokens retidos. |
| LSTM / BiLSTM | Estados recorrentes e portas de memória; a BiLSTM lê nas duas direções e possui mais parâmetros. |
| CNN 1D | Filtros locais, ReLU e max pooling sobre janelas válidas; comparação de larguras. |

No núcleo, usamos embeddings de 64 dimensões, 64 unidades ocultas, vocabulário de até 30 mil IDs, sequências de 32 tokens (48 na extensão), lotes de 256, Adam (0,001), entropia cruzada binária e dropout 0,25, com controle sem dropout. O early stopping monitora a perda de validação, com paciência de duas épocas e restauração dos melhores pesos. As CNNs arquivadas usam embeddings de 32 dimensões, 48 tokens e lotes de 512. Os principais contrastes neurais usam sementes 42, 43 e 44.

A retropropagação aplica a regra da cadeia para calcular os gradientes da perda em relação aos parâmetros, e Adam atualiza os pesos. A métrica principal, macro-F1, é a média do F1 de cada classe, com F1 = 2 × precisão × recall / (precisão + recall). Também reportamos accuracy, precisão, recall, F1 por classe e matrizes de confusão. Os ICs de 95% nos testes por autor usam 2.000 reamostragens pareadas; são condicionais aos ajustes realizados, não à variabilidade completa de futuros treinos.

### 3.1 Comparação de desempenho e quantidade de dados

| Modelo (300k) | Macro-F1 | Accuracy | Ajustes | Parâmetros |
| --- | --- | --- | --- | --- |
| Majoritária | 33,48% | 50,32% | 1 | — |
| TF-IDF palavras | 80,43% | 80,43% | 1 | 100.001 |
| TF-IDF palavras + caracteres | 81,44% | 81,44% | 1 | 175.001 |
| MLP | 79,52% | 79,54% | 3 | 1.924.225 |
| LSTM natural | 81,14% | 81,15% | 3 | 1.953.089 |
| LSTM embaralhada | 79,74% | 79,75% | 3 | 1.953.089 |
| BiLSTM | 81,43% | 81,44% | 3 | 1.986.177 |

*Fonte: validation_summary.csv do retreinamento. As redes são médias de três ajustes; o lexical tem um ajuste. Parâmetros lexicais são coeficientes e intercepto, não o custo total do pipeline.*

*Figura 1. Curvas de validação: pontos observados; MLP não medida em 200 mil. Fonte: validation_summary.csv e learning curves arquivadas. (gráfico disponível no PDF).*

A LSTM supera a MLP em 1,62 p.p. na validação de 300 mil, mas fica 0,30 p.p. atrás do lexical mais forte. A BiLSTM ganha 0,29 p.p. sobre a LSTM; o aumento de parâmetros impede atribuição exclusiva à bidirecionalidade. De 100k a 300k, os ganhos são 2,32 (LSTM), 1,16 (MLP) e 1,19 p.p. (lexical). O ajuste de 200k da LSTM foi em CPU e os extremos em GPU; o vocabulário também muda. Não extrapolamos além de 300k.

## 4. Informação sequencial e diagnósticos

### 4.1 Ablação controlada da ordem

Treinamos e avaliamos a mesma LSTM em duas condições: ordem natural e permutação fixa dos mesmos IDs retidos. Mantivemos arquitetura, vocabulário, tokens, comprimento, máscara e hiperparâmetros. O Teste A contém 32.274 tweets de 13.217 autores reservados. Essa comparação isola melhor a contribuição da sequência do que comparar arquiteturas distintas.

| Semente | Ganho da ordem (p.p.) | IC 95% (p.p.) |
| --- | --- | --- |
| 42 | +1,757 | [+1,448; +2,051] |
| 43 | +1,266 | [+0,966; +1,575] |
| 44 | +1,564 | [+1,253; +1,887] |
| mean | +1,529 | [+1,282; +1,778] |

No Teste A, a LSTM ordenada obteve 81,25% e a embaralhada 79,72% de macro-F1 médio. O ganho de 1,529 p.p. foi positivo nas três sementes. A BiLSTM individual obteve 81,42% e a referência lexical 81,36%; a diferença pareada de +0,065 p.p. teve IC 95% [−0,285; +0,413]. A utilidade da ordem não implica superioridade neural sobre o melhor baseline.

*Figura 2. Ganho da ordem com IC 95%. Esquerda: Teste A. Direita: recortes exploratórios da validação. Fonte: test_order_by_author.csv e validation_language_groups.csv. (gráfico disponível no PDF).*

### 4.2 Análise de linguagem e erros

| Recorte na validação | Tweets | Ganho (p.p.) | IC 95% (p.p.) |
| --- | --- | --- | --- |
| Todos | 20.000 | +1,396 | [+1,095; +1,684] |
| Negação | 4.368 | +3,147 | [+2,123; +4,233] |
| Contraste | 2.233 | +4,674 | [+3,243; +6,222] |
| Sem ambos os marcadores | 14.348 | +1,033 | [+0,698; +1,352] |

A ordem mostrou maior benefício observado nos recortes de contraste e negação. Os grupos podem se sobrepor; seus ganhos não medem diretamente a dificuldade absoluta nem demonstram compreensão semântica. Os contrastes exploratórios não foram ajustados para múltiplas comparações.

### 4.3 Regularização e tokenização

A inclusão do dropout mudou o macro-F1 em −0,075, −0,015 e +0,021 p.p. (média −0,023), sem ganho consistente. A tokenização adaptada a tweets, comparada à separação por espaços na LSTM de 300 mil, trouxe ganho médio de aproximadamente 1,00 p.p. A comparação evidencia que representação e regularização precisam ser avaliadas, além da escolha da arquitetura.

## 5. CNN: limites da arquitetura e replicação

A CNN original usa 16 filtros em cada largura de 2 a 5. A variante de orçamento fixo usa 8, 8, 12, 16 e 20 filtros nas larguras de 1 a 5, mantendo 967.297 parâmetros. A variante aditiva mantém os filtros originais e adiciona oito filtros de largura um (+272 parâmetros). Os pesos são reajustados nas três sementes.

### 5.1 Hipótese sobre ordem e distribuição de filtros

A hipótese exploratória da validação foi que a redistribuição de filtros aumentaria o ganho ao preservar a ordem. No Teste C (55.392 tweets de 23.070 autores), ambas as CNNs se beneficiaram da ordem, mas a vantagem adicional da distribuição 1–5 não foi confirmada. O contraste compara a distribuição inteira dos filtros, não apenas a presença de largura um.

| Amostra | Contraste | Ganho (p.p.) | IC 95% (p.p.) |
| --- | --- | --- | --- |
| Validação | Ordem: 2–5 | +0,714 | [+0,382; +1,043] |
| Validação | Ordem: 1–5 | +0,944 | [+0,622; +1,255] |
| Validação | Diferença dos ganhos | +0,230 | [+0,010; +0,448] |
| Teste C | Ordem: 2–5 | +1,052 | [+0,855; +1,251] |
| Teste C | Ordem: 1–5 | +1,122 | [+0,939; +1,322] |
| Teste C | Diferença dos ganhos | +0,070 | [-0,061; +0,204] |

### 5.2 Por que a CNN original não usa um token isolado?

Com apenas um token, nenhuma janela de largura 2–5 é válida. Depois do mascaramento e pooling, o vetor h fica zerado; a saída z = wᵀh + b reduz-se a z = b e p = sigmoid(b). Para entropia cruzada binária, a regra da cadeia fornece ∂L/∂b = p − y e ∂L/∂wⱼ = (p − y)hⱼ = 0. A verificação por diferenças finitas no notebook confirma o gradiente do viés. Filtros de largura um tornam possível aproveitar embeddings de tokens isolados.

*Figura 3. Acertos por semente na reserva independente de 85 autores. Fonte: extensions/cnn_replication/model_scores.csv (arquivo histórico). (gráfico disponível no PDF).*

A CNN original previu positivo para todos os 85 textos e acertou 48. A aditiva acertou 57, 57 e 58; a alternativa de mesmo orçamento, 58, 58 e 60. O ganho médio de macro-F1 da aditiva frente à original foi +25,656 p.p. (IC 95% [14,454; 35,342]). A reserva é pequena e 44 tokens eram desconhecidos; não se trata de ganho geral em tweets. No Teste C completo, a aditiva ganhou +0,172 p.p. (IC [0,076; 0,267]) sobre a original. A diferença aditiva versus orçamento fixo foi inconclusiva no Teste C (+0,003 p.p.; IC [−0,092; 0,097]).

## 6. Combinação de modelos e generalização

Na validação, selecionamos a combinação 50/50 entre a regressão logística de palavras/caracteres e a média das probabilidades de três BiLSTMs de 48 tokens. A referência neural foi o ensemble BiLSTM48 e o limiar comum, 0,50. A comparação congelada foi avaliada no Teste B, com 31.760 tweets de novos autores.

| Modelo | Accuracy | Precisão macro | Recall macro | Macro-F1 |
| --- | --- | --- | --- | --- |
| TF-IDF + LR | 81,30% | 81,31% | 81,31% | 81,30% |
| BiLSTM (ensemble) | 81,50% | 81,51% | 81,47% | 81,48% |
| Combinação | 82,14% | 82,14% | 82,14% | 82,14% |

| Modelo | VN | FP | FN | VP |
| --- | --- | --- | --- | --- |
| TF-IDF + LR | 12.982 | 3.171 | 2.769 | 12.838 |
| BiLSTM | 13.371 | 2.782 | 3.095 | 12.512 |
| Combinação | 13.318 | 2.835 | 2.837 | 12.770 |

*Fonte: followup_confirmation.csv. Linhas da matriz de confusão correspondem à classe real; colunas, à prevista. VN/VP: verdadeiros negativos/positivos; FP/FN: falsos positivos/negativos.*

O ensemble lexical–neural recuperou 907 acertos e perdeu 702 frente à BiLSTM: saldo de +205, ganho de macro-F1 de +0,654 p.p. (IC 95% [0,413; 0,892]). Nos 3.533 desacordos entre componentes, a combinação acertou 2.003; ambos erraram juntos 4.142 exemplos. Em 36 pares sintéticos de inversão de polaridade, a BiLSTM ordenou corretamente 29 pares, mas acertou ambos os textos em nove; a combinação ordenou 28 e acertou ambos em dois. O exemplo “I thought I would hate the movie, but I love it” recebeu 0,597 da BiLSTM, 0,381 do lexical e 0,489 da combinação: o acerto neural virou erro no limiar de 0,50.

### 6.1 Avaliação externa

| Base | n | Lexical | BiLSTM | Combinação |
| --- | --- | --- | --- | --- |
| Sentiment140 manual | 306 | 80,91% | 82,65% | 82,30% |
| TweetEval binário | 6.340 | 66,63% | 64,57% | 66,36% |
| Amazon Beauty 2023 | 2.000 | 76,85% | 75,76% | 77,85% |

*Fonte: extensions/followup/external_metrics.csv. Modelos reajustados em CPU com configurações congeladas; não necessariamente os mesmos pesos internos.*

Nos 306 tweets manuais, os ICs das diferenças da combinação versus lexical e neural incluem zero. No TweetEval e Amazon, a combinação supera a BiLSTM (+1,787 e +2,086 p.p.; ICs [1,079; 2,465] e [0,944; 3,262]), mas não demonstra superioridade conclusiva sobre o lexical. No Reddit 2024 (3.595 comentários), o contraste contra BiLSTM muda de +2,499 p.p. [1,573; 3,434] com limiares por modelo para −0,388 p.p. [−1,326; 0,536] com 0,50 comum; reamostragem por comentário. No IMDb (488 pares), a vantagem lexical sobre BiLSTM cai de 12,22 para 2,61 p.p. ao igualar o prefixo de 48 tokens; 970 de 976 textos foram truncados, mantendo o rótulo da resenha completa.

## 7. Custo, limitações e conclusão

### 7.1 Trade-off computacional e qualidade das probabilidades

| Modelo | ms/texto | RSS MiB | Brier | Log loss | ECE-10 |
| --- | --- | --- | --- | --- | --- |
| Lexical | 0.107 | 247 | 0.1330 | 0.4184 | 0.0179 |
| BiLSTM ensemble | 0.644 | 705 | 0.1292 | 0.4031 | 0.0070 |
| Combinação | 0.761 | 768 | 0.1257 | 0.3958 | 0.0199 |

Benchmark histórico em CPU, lote de 256 textos, mediana de cinco repetições após aquecimento. A combinação custa 7,10 vezes o tempo do lexical nesse cenário. Possui menor Brier e log loss no Teste B, mas a BiLSTM tem menor ECE-10. Não há garantia de melhor calibração em todas as métricas nem de latência equivalente em produção.

*Figura 4. LSTM natural, 300 mil tweets, semente 44, retreinamento. Perda de validação mínima na época 2; o early stopping restaura seus pesos. (gráfico disponível no PDF).*

### 7.2 Limitações e trabalho futuro

O Sentiment140 usa supervisão distante de 2009, portanto desempenho representa concordância com um proxy de polaridade. Separar autores e remover duplicatas exatas normalizadas reduz, mas não elimina, vazamento por quase-duplicatas e tópicos. O efeito isolado da ambiguidade ou erro de rótulo não foi quantificado. Três sementes limitam a caracterização da variabilidade de treino; os ICs por autor condicionam nos modelos ajustados. Recortes e pares sintéticos são diagnósticos, não estimativas de prevalência. As populações externas e seus protocolos de rótulo diferem. A avaliação cega de 240 posts do Bluesky, com duas anotações independentes e kappa de Cohen, permanece trabalho futuro, sem resultados reportados.

### 7.3 Conclusão

A LSTM aproveita informação sequencial e ganhou mais com o volume de dados no intervalo observado, mas não superou o baseline lexical na validação principal. A CNN mostra como a estrutura da rede limita a informação acessível, e o ensemble apresenta complementaridade sem superioridade universal. Assim, o valor da complexidade arquitetural deve ser estabelecido por experimentos controlados, testes reservados e análise de custo, não presumido a partir da arquitetura.

### 8. Reprodutibilidade e materiais

O notebook de publicação contém o código do núcleo e os resultados históricos incorporados. O ZIP do retreinamento (80 arquivos) inclui 42 ajustes iniciais, três BiLSTMs adicionais, históricos, métricas e previsões/probabilidades anonimizadas. As métricas centrais de validação, Testes A/B e intervalos arquivados coincidem com os novos CSVs. Ambiente registrado: Python 3.13.16, TensorFlow 2.21.0, scikit-learn 1.6.1, NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, GPU. O modo padrão (RETREINAR=False; AVALIAR_BLUESKY=False) lê os registros; o apêndice B permite retreinar. As extensões CNN e externas não foram retreinadas nessa execução; seus scripts e pesos devem ser disponibilizados separadamente, quando disponíveis. Não publicamos fichas brutas do Bluesky.

### Referência e fontes

*Go, A.; Bhayani, R.; Huang, L. (2009). Twitter Sentiment Classification using Distant Supervision. Artigo: https://www-cs-faculty.stanford.edu/people/alecmgo/papers/TwitterDistantSupervision09.pdf. Corpus: https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip. Fontes internas: notebook final de publicação, Project3_results (2).zip e tabelas incorporadas das extensões (Sentiment140 manual, TweetEval, Amazon Beauty 2023, BESSTIE/Reddit 2024 e IMDb).*

# Deep Learning for Sentiment Analysis — Sentiment140

### Comparando arquiteturas neurais e a escalabilidade do volume de treino

**Luiza Ehrenberger e Mariana Albuquerque** · Insper · Machine Learning 1 · Projeto 3 — Deep Learning

---

## 🎥 Vídeo da apresentação

### 👉 **[Assista no YouTube: https://youtu.be/jJre5IPuWco](https://youtu.be/jJre5IPuWco)** 👈

---

## Sobre o projeto

> *"I thought I would love the movie, but I hate it."*

Trocar *love* e *hate* de posição muda a opinião expressa no fim da frase. Uma representação que apenas conta palavras recebe os mesmos sinais nas duas versões; uma rede que processa sequências pode distingui-las. O projeto investiga **quando essa capacidade melhora a classificação de sentimento em tweets em inglês**.

**Objetivo:** investigar como a arquitetura neural e o volume de treino afetam a classificação de sentimento e até que ponto os resultados se mantêm em novos autores e outros domínios.

**Dados:** [Sentiment140](http://help.sentiment140.com/for-students) — 1.600.000 tweets de 2009, com rótulos inferidos de emoticons (classes 0 e 4).

## Modelos comparados

| Modelo | Papel no experimento |
|---|---|
| Regressão logística + TF-IDF (palavras, bigramas, caracteres) | Referência lexical competitiva |
| MLP com embeddings (média dos vetores) | Controle: insensível à ordem das palavras |
| LSTM / BiLSTM | Modelos sequenciais; comparação ordem natural × embaralhada |
| CNN 1D | Testa se padrões locais bastam; análise de textos com um único token |
| Combinação (regressão logística + média de 3 BiLSTMs) | Quando combinar léxico e rede recorrente melhora a decisão |

## Principais resultados

- **Ordem importa:** a LSTM ganhou **1,53 p.p. de macro-F1** ao receber os tokens na ordem natural (vs. permutação fixa dos mesmos tokens), consistente nas 3 sementes (42, 43, 44).
- **Mais dados ajudam:** de 100 mil a 300 mil tweets, a LSTM ganhou 2,32 p.p., a MLP 1,16 p.p. e a regressão logística 1,19 p.p. de macro-F1.
- **BiLSTM × lexical:** com 300 mil tweets, praticamente empatados (0,8143 vs. 0,8144); aprender com a ordem não é o mesmo que superar o melhor método lexical.
- **CNN:** preservar a ordem ajudou ambas as CNNs em novos autores; a CNN "aditiva" (filtros de largura 1 extras) recuperou erros em textos de um único token que a original não conseguia acertar.
- **Combinação de modelos:** superou a BiLSTM no agregado do Teste B e em TweetEval e Amazon; em outros domínios (Sentiment140 manual, Reddit) o benefício depende do limiar e os intervalos incluem zero.
- **Limitações:** as avaliações externas e extensões CNN são registros arquivados; a avaliação no Bluesky não é um resultado concluído.

## Estrutura do repositório

| Arquivo | Descrição |
|---|---|
| `Project3_Sentiment140_Entrega_Final.ipynb` | **Notebook da entrega final** (método, evidências, conclusão e apêndices) |
| `project3_sentiment140_entrega_final.py` | Versão em script do notebook final |
| `Project3_Sentiment140.ipynb` / `.py` | Versão anterior do notebook/script |
| `Project3_Apresentacao_P3_Luiza_Ehrenberger_Mariana_Albuquerque.pptx` | Slides da apresentação |
| `Video_apresentacao.mp4` | Gravação da apresentação (também no [YouTube](https://youtu.be/jJre5IPuWco)) |
| `Project3_results.zip` | Resultados arquivados (CSVs e registros) |

## Como executar

1. Abra `Project3_Sentiment140_Entrega_Final.ipynb` (Jupyter ou Google Colab).
2. Use **Executar tudo** com as opções padrão: as análises tabulares são refeitas em CPU a partir dos resultados históricos incorporados ao notebook.
3. O **retreino** completo dos modelos é opcional e fica desativado por padrão, no Apêndice B (requer GPU e o corpus Sentiment140 original).

## Autoras

- Luiza Ehrenberger
- Mariana Albuquerque

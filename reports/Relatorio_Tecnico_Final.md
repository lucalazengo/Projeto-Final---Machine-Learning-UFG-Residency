# Relatório Técnico Final: Classificação de Petições Judiciais (TJGO)
**Projeto:** Classificação Semi-Supervisionada e Auto-Supervisionada de Petições (Fato, Tese, Ruído)  
**Data:** 12 de Dezembro de 2025  
---

## 1. Resumo Executivo

Este projeto teve como objetivo desenvolver e validar modelos de Machine Learning para a classificação automática de segmentos de petições judiciais do Tribunal de Justiça de Goiás (TJGO) em três categorias: **Fato** (relato dos autos), **Tese** (fundamentação jurídica) e **Ruído** (cabeçalhos, rodapés).

O desafio central consistia em atingir alta performance (**F1-Macro ≥ 0.85**) utilizando um volume reduzido de dados rotulados (Cenário **Low-Resource**: apenas 1.000 amostras), validando hipóteses de aprendizado Semi-Supervisionado e Transfer Learning.

**Resultados Principais:**
- **Baseline Supervisionado (TF-IDF + SVM)** atingiu **F1 0.87** com apenas 1.000 amostras, superando a expectativa inicial.
- **Hipótese H-1 (Self-Training)**: Atingiu **F1 0.85**, confirmando a viabilidade, mas apresentando leve degradação em relação ao baseline devido à introdução de ruído nas pseudo-labels.
- **Hipótese H-2 (BERT Domain-Adaptive)**: Atingiu **F1 0.93**, demonstrando superioridade significativa ao capturar nuances semânticas complexas entre "Fato" e "Tese".

---

## 2. Contexto e Objetivos

### 2.1 O Problema de Negócio
O processamento manual de petições e sentenças é oneroso. A identificação automática das seções de "Fato" e "Tese" permite indexação inteligente, busca semântica avançada e suporte à decisão. O **Ruído** deve ser filtrado com alta precisão para não "sujar" as bases de conhecimento.

### 2.2 Metas Técnicas
1.  **Limpeza de Dados**: Garantir integridade e não-vazamento (leakage) entre treino e teste.
2.  **Cenário de Escassez**: Simular um ambiente onde a rotulação é cara, limitando o treino supervisionado a 1.000 exemplos (~5% do dado original).
3.  **H-1 (Semi-Supervisionado)**: Validar se o uso de 16.000 dados não-rotulados via *Self-Training* melhora a performance.
4.  **H-2 (Auto-Supervisionado)**: Validar se o pré-treinamento de modelos de linguagem (BERT) no domínio jurídico melhora a distinção entre classes complexas.

---

## 3. Metodologia: Etapas Executadas

### 3.1 Data Preparation (Etapa 2 e 3)
A análise exploratória revelou a presença de **1.298 duplicatas exatas**, representando um risco crítico de *data leakage* (mesmo texto no treino e teste).
- **Ação**: Remoção das duplicatas e limpeza de nulos.
- **Split**: Divisão estratificada 70% Treino (17.837 docs) / 30% Teste (7.645 docs).
- **Simulação Low-Resource**: Do conjunto de treino, separou-se uma amostra de **1.000 itens (L)** como "Rotulados". O restante (~16k) foi tratado como "Não-Rotulados (U)".
- **Chunking**: Implementada estratégia de janelamento deslizante (512 tokens com stride 128) para compatibilidade com modelos Transformer (BERT).

### 3.2 Baseline Supervisionado (Etapa 4 e 5A)
Para estabelecer uma linha base sólida, utilizou-se uma abordagem clássica:
- **Features**: TF-IDF (N-grams 1 a 2, max 20k features).
- **Modelo**: LinearSVC (Support Vector Machine) e SGDClassifier.
- **Justificativa**: SVMs são extremamente eficientes em alta dimensionalidade e servem como 'teto' para métodos rasos.

### 3.3 Experimento Semi-Supervisionado (Etapa 5B - H-1)
Utilizou-se a técnica de **Self-Training**:
1.  Treina-se um modelo base nos dados rotulados (L).
2.  O modelo prediz rótulos para os dados não-rotulados (U).
3.  Amostras com alta confiança (> 0.90) são incorporadas ao treino como "pseudo-labels".
4.  O processo se repete iterativamente.

### 3.4 Experimento Auto-Supervisionado (Etapa 6 e 7 - H-2)
Utilizou-se o estado da arte em NLP (Transformers):
1.  **Domain Adaptation (MLM)**: O modelo `neuralmind/bert-base-portuguese-cased` foi submetido a um pós-treino (Masked Language Modeling) usando todo o corpus de texto (L + U) para adaptar o vocabulário e embeddings à linguagem jurídica específica do TJGO.
2.  **Fine-Tuning**: O modelo resultante foi refinado (supervisionado) usando apenas as 1.000 amostras rotuladas para a tarefa de classificação final.

---

## 4. Resultados Detalhados

A tabela abaixo consolida os resultados obtidos no conjunto de teste (F1-Macro).

| Experimento | Modelo | Dados Usados | F1-Macro | Análise |
| :--- | :--- | :--- | :--- | :--- |
| **Referência (Topline)** | SVM + TF-IDF | 100% Treino (17k) | **0.96** | O teto teórico se tivéssemos rotulação total. |
| **Baseline (Low-Resource)** | SVM + TF-IDF | 1.000 (Apenas L) | **0.8759** | Base forte; o texto é bem separável lexicalmente. |
| **H-1 (Semi)** | Self-Training | 1k (L) + 16k (U) | **0.8487** | **Queda de 2.7%**. O modelo propagou erros nas pseudo-labels. |
| **H-2 (Transfer)** | BERT (MLM + FT) | 1.000 (Apenas L*) | **0.9328** | **Melhor Resultado Low-Resource**. Ganho de ~6% sobre baseline. |

*\*Nota: O BERT usou os dados não rotulados apenas na fase não-supervisionada de adaptação de domínio.*

### 4.1 Análise da Hipótese H-1 (Self-Training)
A hipótese de que adicionar dados não rotulados melhoraria o modelo **não se confirmou diretamente** com a abordagem simples de Self-Training.
- **Diagnóstico**: A classe `Tese` sofreu redução de F1 (de 0.83 para 0.80). Isso indica que "Fato" e "Tese" compartilham vocabulário jurídico denso. O modelo base, ao errar previsões com alta confiança, "ensinou errado" ao modelo nas iterações seguintes (viés de confirmação), poluindo a fronteira de decisão.
- **Lição**: Para Semi-Supervisionado funcionar neste dataset, seria necessário algoritmos mais robustos a ruído (ex: Label Spreading) ou filtragem humana ativa (Human-in-the-loop).

### 4.2 Análise da Hipótese H-2 (BERT)
A abordagem com Transformers foi validada com sucesso.
- **Por que funcionou melhor?**: O TF-IDF (Baseline) olha apenas para a *frequência* das palavras. O BERT olha para o *contexto*.
    - Um "Fato" diz: *"O autor alega que comprou..."*
    - Uma "Tese" diz: *"Conforme artigo X, a compra configura..."*
    - Palavras como "compra" aparecem em ambos, confundindo o TF-IDF. O BERT entende que a *posição* e a *sintaxe* ao redor de "compra" mudam o sentido semântico.
- **Impacto**: O modelo atingiu 0.93 com apenas 5% dos dados, chegando muito próximo do modelo treinado com 100% dos dados (0.96). Isso significa uma **economia potencial de 95% no esforço de rotulação manual**.

---

## 5. Recomendações e Próximos Passos

Baseado nos resultados, recomenda-se a seguinte estratégia para produtização:

1.  **Adoção do Modelo BERT-Jurídico**:
    - O modelo final (`models/bert_finetuned_legal`) deve ser o escolhido para implantação.
    - **Ação**: Realizar o treinamento completo em ambiente com GPU (Google Colab ou similar) por mais épocas (3 a 5) para estabilizar o F1 acima de 0.94.

2.  **Pipeline de Inferência**:
    - Como as petições podem ser longas (> 512 tokens), o sistema em produção deve implementar o **Sliding Window Inference**:
        1. Quebrar o documento longo em janelas de 512 tokens com sobreposição.
        2. Classificar cada janela independentemente.
        3. Agregar os resultados (Votação majoritária ou média de logits) para decidir a classe do documento ou segmentar o documento visualmente por parágrafos.

3.  **Melhoria Contínua (Active Learning)**:
    - Ao invés de *Self-Training* cego, implementar *Active Learning*. O modelo deve apontar quais documentos ele tem **menor certeza** (entropia alta) e enviar apenas esses para revisão humana. Isso maximiza o ganho de performance com o menor esforço humano possível.

4.  **Monitoramento de "Ruído"**:
    - A classe `Ruído` obteve 0.98 de precisão. Recomenda-se um filtro estrito: qualquer texto classificado como Ruído deve ser descartado ou arquivado separadamente, limpando o banco de dados de busca.

## 6. Conclusão
O projeto demonstrou que é tecnicamente viável construir um classificador jurídico de alta performance para o TJGO com investimento mínimo em rotulação manual, graças ao poder do **Transfer Learning (BERT adaptado)**. As técnicas avaliadas fornecem um caminho claro para a automação da triagem processual com precisão e eficiência.

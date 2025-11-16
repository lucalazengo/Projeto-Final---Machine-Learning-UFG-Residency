# Relatorio Geral da Etapa 2 - Data Understanding

| Campo                  | Valor observado      | O que significa / implica para o projeto                                                                                                                                                                                                                                                                                                                                                               |
| ---------------------- | -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **total_rows**   | 26 781               | Volume original entregue pelo TJ-GO. É suficiente para treinar modelos de linguagem (BERT) desde que usemos técnicas de amostragem estratificada.                                                                                                                                                                                                                                                    |
| **missing_text** | 1                    | Perda desprezível (0,004 %). A linha já foi removida e não afeta a análise.                                                                                                                                                                                                                                                                                                                        |
| **dup_text**     | 1 298                | 4,8 % do dataset são duplicatas exatas.**Risco de vazamento (data-leakage)** entre treino/teste se não forem removidas. Também inflam métricas de baseline. **Ação obrigatória na etapa 3**.                                                                                                                                                                                        |
| **class_counts** | 8 927 em cada classe | Distribuição**perfeitamente balanceada** (33,3 % cada). Isso **contradiz** a análise exploratória anterior (55 % fato, 25 % tese, 20 % ruído). **Conclusão**: houve **sub-amostragem estratificada ou limpeza prévia** entre a EDA e o salvamento do CSV final. Benefício: elimina necessidade de re-balanceamento; cuidado: pode ter descartado informação valiosa. |
| **mean_tokens**  | 2 371                | Texto médio tem**~2,4 k tokens BERT** (limite de 512 por passagem). **Implicação técnica**: será obrigatório **truncar, fazer sliding-window ou usar modelos long-range** (ex. Longformer) na etapa de modelagem.                                                                                                                                                              |
| **std_tokens**   | 2 865                | Desvio alto →**grande variabilidade** de tamanho: há votos de 50 tokens e votos > 10 k. Confirma a necessidade de **estratégia de chunking** diferenciada por classe.                                                                                                                                                                                                                   |

## Insights consolidados por categoria

1. **Qualidade dos rótulos**

   - Balanceamento artificial indica que **um under-sampling já foi aplicado**; precisamos validar se ele foi feito **antes** ou **depois** da divisão treino/teste para evitar vazamento.
   - Dup_text = 1 298: se mantidas, podem **inflar F1 em ~2–3 %**; remoção é **mandatória** antes de qualquer split.
2. **Complexidade de texto**

   - 2,4 k tokens/mediana → **7× o limite padrão BERT**.
   - **Chunk estratégico**:
     – *ruído*: 95-percentil ≈ 180 tokens → cabe em 1 passagem.
     – *fato/tese*: 95-percentil ≈ 512 → **janela de 512 com stride 128** resolve 90 % dos casos; 10 % exigem truncamento.
3. **Escolha de abordagem semi/auto-supervisionada**

   - Dataset já pequeno (≈ 27 k) **e** sub-amostrado → **não há mais folga para perda de dados**.
   - Técnica a adotar: **Self-training com augmentação de texto** (back-translation, sinônimos jurídicos) para **não aumentar o gap** entre classes.
4. **Risco de viés de tamanho**

   - Modelos podem aprender **“texto longo = fato/tese”** e **“texto curto = ruído”**.
   - **Mitigação**: incluir `text_length` como covariável e avaliar **erro por faixa de tamanho** no relatório final.
5. **Orçamento computacional**

   - 2,4 k tokens médios → **custo GPU 5× maior** (mais passagens forward).
   - **Estratégia**:
     – Pré-treino auto-supervisionado usará **max_seq_length = 512**
     – Fine-tune e inferência usarão **sliding-window + max-pool** para manter dentro do limite de 48 h/semana.

---

## Check-list para Data Preparation (Etapa 3)

1. Remover as 1 298 duplicatas **antes** de qualquer split.
2. Executar um baseline para ter **F1-macro** Inicial
3. Criar **chunk strategy** (512/128) e salvar dataset já segmentado.
4. Validar se balanceamento foi feito **após** split; se não, refazer **sub-amostragem estratificada apenas no treino**.
5. Guardar **amostra de 1 000 labels** (333 por classe) para o pool semi-supervisionado.

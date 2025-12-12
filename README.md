# Projeto Final - Machine Learning UFG Residency

Este projeto visa a classificação de petições judiciais (fato, tese, ruído) utilizando aprendizado de máquina semi-supervisionado e modelos de linguagem (BERT).

## Estrutura do Projeto

- `src/`: Códigos fonte para preparação de dados, treinamento e avaliação.
- `data/`: Diretório para dados (brutos e processados). **Nota:** Os dados não estão incluídos no repositório.
- `models/`: Diretório para salvar os modelos treinados.
- `reports/`: Relatórios gerados.

## Pré-requisitos

- Python 3.8+
- Instalar dependências:
  ```bash
  pip install -r requirements.txt
  ```

## Configuração dos Dados

Para executar o pipeline, você precisa do arquivo de dados original:

1. Crie a pasta `data/raw_data/` na raiz do projeto.
2. Coloque o arquivo `dataset_FINAL.csv` (o dataset original) dentro de `data/raw_data/`.

## Execução do Pipeline

O pipeline é dividido em etapas sequenciais. Execute os scripts na ordem abaixo para gerar os artefatos.

### 1. Preparação dos Dados (Etapa 3)

Este script carrega o `dataset_FINAL.csv`, remove duplicatas, trata nulos, realiza o split estratificado (Train/Test), separa a amostra rotulada (1k) para o experimento semi-supervisionado e gera chunks para o BERT.

```bash
python src/step_03_data_preparation.py
```

**Artefatos gerados em `data/processed/`:**
- `train.csv`, `test.csv`
- `labeled_1k.csv`, `unlabeled_remainder.csv`
- `train_chunks.csv`, `test_chunks.csv`

### 2. Baseline (Etapa 4)

Executa um modelo baseline (TF-IDF + LinearSVC) para estabelecer um ponto de comparação.

```bash
python src/step_04_baseline_model.py
```

**Artefatos gerados em `reports/`:**
- `baseline_results.txt`

### 3. Experimento Semi-Supervisionado (H-1) (Etapa 5)

Testa a hipótese H-1 comparando um classificador treinado apenas com 1.000 rótulos vs. Self-Training usando os dados não rotulados.

```bash
python src/step_05_semisupervised_experiment.py
```

**Artefatos gerados em `reports/`:**
- `experiment_h1_results.txt`

### 4. BERT Pre-training (MLM) (Etapa 6)

Realiza o ajuste fino (fine-tuning) "Domain-Adaptive" do BERT (Masked Language Modeling) usando o corpus de treino.

*Nota: Os scripts `step_06` e `step_07` estão configurados com limites de passos (`max_steps`) para demonstração rápida (modo debug). Para o treinamento completo, edite os arquivos removendo esses limites.*

```bash
python src/step_06_bert_mlm.py
```

**Artefatos gerados em `models/bert_mlm_legal/`:**
- Modelo BERT adaptado ao domínio jurídico.

### 5. BERT Fine-tuning (Classificação) (Etapa 7)

Realiza o fine-tuning final do BERT para a tarefa de classificação (H-2), utilizando o modelo pré-treinado na etapa anterior.

```bash
python src/step_07_bert_finetuning.py
```

**Artefatos gerados em `models/bert_finetuned_legal/` e `reports/`:**
- Modelo final de classificação.
- `experiment_h2_results.txt`

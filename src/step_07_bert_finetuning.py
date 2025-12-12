import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report
import os

class TextClassificationDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        label = self.labels[item]

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_token_type_ids=False,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    f1 = f1_score(labels, preds, average='macro')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1_macro': f1,
    }

def main():
    print("Starting Step 7: BERT Fine-Tuning (Downstream Task)...")

    # 1. Configs
    if os.path.basename(os.getcwd()) == 'src':
        ROOT_DIR = os.path.dirname(os.getcwd())
    else:
        ROOT_DIR = os.getcwd()
        
    PROCESSED_DIR = os.path.join(ROOT_DIR, 'data', 'processed')
    MODEL_MLM_DIR = os.path.join(ROOT_DIR, 'models', 'bert_mlm_legal')
    MODEL_FINAL_DIR = os.path.join(ROOT_DIR, 'models', 'bert_finetuned_legal')
    REPORT_DIR = os.path.join(ROOT_DIR, 'reports')
    os.makedirs(MODEL_FINAL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    # 2. Load Data
    print("Loading datasets...")
    df_train = pd.read_csv(os.path.join(PROCESSED_DIR, 'labeled_1k.csv')).dropna(subset=['text', 'label_text'])
    df_test_full = pd.read_csv(os.path.join(PROCESSED_DIR, 'test.csv')).dropna(subset=['text', 'label_text'])
    df_test = df_test_full.head(200) # Use subset for CPU demo speed
    print(f"Test Subset: {len(df_test)} (Full size: {len(df_test_full)})")
    
    # 3. Label Encoding
    le = LabelEncoder()
    df_train['label'] = le.fit_transform(df_train['label_text'])
    df_test['label'] = le.transform(df_test['label_text'])
    num_labels = len(le.classes_)
    print(f"Classes: {le.classes_}")

    # 4. Tokenizer & Model
    # Try to load from the locally adapted model (Step 6)
    # If not found (e.g. skipped), fall back to base
    model_source = MODEL_MLM_DIR if os.path.exists(MODEL_MLM_DIR) else 'neuralmind/bert-base-portuguese-cased'
    print(f"Loading model from: {model_source}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = AutoModelForSequenceClassification.from_pretrained(model_source, num_labels=num_labels)

    # 5. Prepare Datasets
    print("Tokenizing...")
    # Using smaller max_len for CPU speed test if needed, but 512 is standard. 
    # For speed, I'll use 256 for POC if CPU.
    max_len = 256
    
    train_dataset = TextClassificationDataset(
        texts=df_train['text'].to_numpy(),
        labels=df_train['label'].to_numpy(),
        tokenizer=tokenizer,
        max_len=max_len
    )
    
    test_dataset = TextClassificationDataset(
        texts=df_test['text'].to_numpy(),
        labels=df_test['label'].to_numpy(),
        tokenizer=tokenizer,
        max_len=max_len
    )

    # 6. Training Arguments
    use_fp16 = torch.cuda.is_available()
    
    training_args = TrainingArguments(
        output_dir=MODEL_FINAL_DIR,
        num_train_epochs=1, # Demo: 1 epoch for POC
        per_device_train_batch_size=4,
        per_device_eval_batch_size=8,
        warmup_steps=10, # small warmup
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50, # frequent eval
        save_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        fp16=use_fp16,
        # SPEED LIMITS FOR CPU DEMO
        max_steps=50, # Cap at 50 steps (~15 mins maybe on CPU? or less)
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    # 7. Train
    print("Starting Fine-tuning (H-2)...")
    trainer.train()

    # 8. Final Eval
    print("Evaluating...")
    test_results = trainer.predict(test_dataset)
    
    y_pred = test_results.predictions.argmax(-1)
    y_true = test_results.label_ids
    
    f1 = f1_score(y_true, y_pred, average='macro')
    print(f"Final Macro F1: {f1:.4f}")
    
    report = classification_report(y_true, y_pred, target_names=le.classes_)
    print(report)
    
    # Save Report
    res_path = os.path.join(REPORT_DIR, 'experiment_h2_results.txt')
    with open(res_path, 'w') as f:
        f.write("RELATORIO EXPERIMENTO H-2 (BERT AUTO-SUPERVISIONADO + FINE-TUNING)\n")
        f.write("==================================================================\n")
        f.write(f"Model Source: {model_source}\n")
        f.write(f"Training Samples: {len(df_train)}\n")
        f.write("-" * 40 + "\n")
        f.write(f"METRICA: F1-MACRO: {f1:.4f}\n")
        f.write("-" * 40 + "\n")
        f.write("Classification Report:\n")
        f.write(report)
    
    print(f"Results saved to {res_path}")
    
    # Save Final Model
    trainer.save_model(MODEL_FINAL_DIR)
    tokenizer.save_pretrained(MODEL_FINAL_DIR)

if __name__ == "__main__":
    main()

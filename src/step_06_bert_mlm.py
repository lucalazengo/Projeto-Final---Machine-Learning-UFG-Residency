import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM, DataCollatorForLanguageModeling, Trainer, TrainingArguments
from transformers import LineByLineTextDataset
import os
import math

def main():
    print("Starting Step 6: BERT Domain-Adaptive Pretraining (MLM)...")

    # 1. Configs
    if os.path.basename(os.getcwd()) == 'src':
        ROOT_DIR = os.path.dirname(os.getcwd())
    else:
        ROOT_DIR = os.getcwd()
        
    PROCESSED_DIR = os.path.join(ROOT_DIR, 'data', 'processed')
    MODEL_DIR = os.path.join(ROOT_DIR, 'models', 'bert_mlm_legal')
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    TRAIN_PATH = os.path.join(PROCESSED_DIR, 'train.csv')
    
    # 2. Prep Text File for MLM
    # HuggingFace LineByLineTextDataset expects a text file
    print("Preparing text corpus from train.csv...")
    if not os.path.exists(TRAIN_PATH):
        print("Error: Train data not found.")
        return
        
    df_train = pd.read_csv(TRAIN_PATH)
    text_corpus_path = os.path.join(PROCESSED_DIR, 'corpus_for_mlm.txt')
    
    # Write only text column to file
    # We use all training data (labeled + unlabeled view) for domain adaptation
    with open(text_corpus_path, 'w', encoding='utf-8') as f:
        for text in df_train['text'].dropna():
            # Basic cleanup: remove newlines within text to keep 1 doc per line
            clean_text = text.replace('\n', ' ').strip()
            if len(clean_text) > 20: # skip tiny junk
                f.write(clean_text + '\n')
                
    print(f"Corpus saved to {text_corpus_path}")

    # 3. Model & Tokenizer
    model_name = 'neuralmind/bert-base-portuguese-cased'
    print(f"Loading base model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    
    # 4. Dataset
    print("Tokenizing corpus (this might take a while)...")
    # Using block_size=128 for speed on CPU (vs 512)
    dataset = LineByLineTextDataset(
        tokenizer=tokenizer,
        file_path=text_corpus_path,
        block_size=128, 
    )
    
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=True, mlm_probability=0.15
    )

    # 5. Training Arguments
    # Detect if CUDA available
    use_fp16 = torch.cuda.is_available()
    
    training_args = TrainingArguments(
        output_dir=MODEL_DIR,
        overwrite_output_dir=True,
        num_train_epochs=1, # Demo: 1 epoch
        per_device_train_batch_size=4, # Small batch for CPU
        save_steps=500,
        save_total_limit=1,
        prediction_loss_only=True,
        logging_steps=10,
        learning_rate=2e-5,
        fp16=use_fp16,
        # SPEED OPTIMIZATION FOR DEMO:
        max_steps=20, # Remove this for real full training
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=dataset,
        eval_dataset=dataset, # evaluate on train for demo
    )
    
    # 6. Train
    print("Starting Training (MLM)...")
    print("NOTE: Limited to 20 steps for demonstration purposes on CPU.")
    trainer.train()
    
    # 7. Save
    print("Saving adapted model...")
    trainer.save_model(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    
    # Optional: Evaluate only if you want metrics, but on CPU it's slow
    # eval_loss = trainer.evaluate()
    # perplexity = math.exp(eval_loss['eval_loss']) if 'eval_loss' in eval_loss else 0
    # print(f"Final Perplexity: {perplexity}")
    
    print(f"Model saved to {MODEL_DIR}")

if __name__ == "__main__":
    main()

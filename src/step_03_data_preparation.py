import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os
import sys

# Try to import transformers, if not available, we might exit or warn
try:
    from transformers import AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Transformers library not found. Please install it using: pip install transformers")

def main():
    print("Starting Step 3: Data Preparation...")
    
    # 1. Configs
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    # Assuming code is in 'src', data is in '../data'
    # Adjust path if running from root
    if os.path.basename(os.getcwd()) == 'src':
        ROOT_DIR = os.path.dirname(os.getcwd())
    else:
        ROOT_DIR = os.getcwd()

    DATA_PATH = os.path.join(ROOT_DIR, 'data', 'raw_data', 'dataset_FINAL.csv')
    PROCESSED_DIR = os.path.join(ROOT_DIR, 'data', 'processed')
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    
    # 2. Load Data
    if not os.path.exists(DATA_PATH):
        print(f"Error: dataset not found at {DATA_PATH}")
        return

    df = pd.read_csv(DATA_PATH)
    print(f"Original Rows: {len(df)}")
    
    # 3. Data Cleaning
    # Remove duplicates
    df_clean = df.drop_duplicates(subset=['text'])
    n_dropped = len(df) - len(df_clean)
    print(f"Removed {n_dropped} duplicates.")
    
    # Remove missing text
    df_clean = df_clean.dropna(subset=['text'])
    print(f"Rows after cleaning: {len(df_clean)}")
    
    # Validate Labels
    # Report says 'label_text' has classes like 'fato', 'tese', 'ruído'? or 'ruido'?
    # Let's check distribution
    print("\nClass Distribution:")
    print(df_clean['label_text'].value_counts())
    
    # 4. Stratified Split
    # 30% Test, 70% Train
    # Using stratify on label_text
    train_df, test_df = train_test_split(
        df_clean, 
        test_size=0.30, 
        stratify=df_clean['label_text'], 
        random_state=42
    )
    
    print(f"\nTrain set size: {len(train_df)}")
    print(f"Test set size: {len(test_df)}")
    
    # Check balance in train
    print("Train balance:")
    print(train_df['label_text'].value_counts(normalize=True))
    
    # 5. Save Splits (Base)
    train_df.to_csv(os.path.join(PROCESSED_DIR, 'train.csv'), index=False)
    test_df.to_csv(os.path.join(PROCESSED_DIR, 'test.csv'), index=False)
    
    # 6. Create Semisupervised Pool (1000 labeled samples)
    # The report says "Guardar amostra de 1.000 labels". 
    # We take separate sample from train_df.
    # The rest will be considered "unlabeled" for the sake of the experiment.
    
    labeled_1k, unlabeled_remainder = train_test_split(
        train_df,
        train_size=1000,
        stratify=train_df['label_text'],
        random_state=42
    )
    
    labeled_1k.to_csv(os.path.join(PROCESSED_DIR, 'labeled_1k.csv'), index=False)
    unlabeled_remainder.to_csv(os.path.join(PROCESSED_DIR, 'unlabeled_remainder.csv'), index=False)
    print(f"Saved labeled_1k.csv ({len(labeled_1k)} rows)")
    
    # 7. Chunking Strategy
    if TRANSFORMERS_AVAILABLE:
        print("\nStarting Chunking Process (512 window / 128 stride)...")
        model_name = 'neuralmind/bert-base-portuguese-cased'
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            def process_chunking(dataframe, output_name):
                chunks = []
                for idx, row in dataframe.iterrows():
                    text = row['text']
                    label = row['label_text'] # Keeping string label
                    doc_id = row.name # Original index
                    
                    tokens = tokenizer.encode(text, add_special_tokens=False)
                    max_len = 512
                    stride = 128
                    
                    if len(tokens) <= max_len:
                        chunks.append({
                            'original_index': doc_id,
                            'chunk_text': tokenizer.decode(tokens),
                            'label_text': label
                         })
                    else:
                        start = 0
                        while start < len(tokens):
                            end = start + max_len
                            chunk_tokens = tokens[start:end]
                            chunks.append({
                                'original_index': doc_id,
                                'chunk_text': tokenizer.decode(chunk_tokens),
                                'label_text': label
                            })
                            if end >= len(tokens):
                                break
                            start += stride
                
                chunk_df = pd.DataFrame(chunks)
                out_path = os.path.join(PROCESSED_DIR, output_name)
                chunk_df.to_csv(out_path, index=False)
                print(f"Saved {output_name}: {len(chunk_df)} chunks")

            # Apply to Train and Test
            # Warning: This might be large.
            # Train: ~18k docs. Mean length 2.4k tokens -> ~5 chunks per doc.
            # Total ~90k chunks. Feasible.
            process_chunking(train_df, 'train_chunks.csv')
            process_chunking(test_df, 'test_chunks.csv')
            
        except Exception as e:
            print(f"Error during chunking: {e}")
    else:
        print("Skipping Chunking (transformers not installed).")

if __name__ == "__main__":
    main()

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score
import os

def main():
    print("Starting Step 4: Baseline Modeling...")
    
    # 1. Configs
    # Attempt to locate root dir
    # If script is in src/, parent is root.
    # If running from root, cwd is root.
    if os.path.basename(os.getcwd()) == 'src':
        ROOT_DIR = os.path.dirname(os.getcwd())
    else:
        ROOT_DIR = os.getcwd()
        
    PROCESSED_DIR = os.path.join(ROOT_DIR, 'data', 'processed')
    TRAIN_PATH = os.path.join(PROCESSED_DIR, 'train.csv')
    TEST_PATH = os.path.join(PROCESSED_DIR, 'test.csv')
    
    if not os.path.exists(TRAIN_PATH):
        print(f"Train data not found at {TRAIN_PATH}. Please run Step 3 first.")
        return

    # 2. Load Data
    print("Loading data...")
    # We use the raw valid text, not chunks, for the TF-IDF baseline to establish a lower-bound.
    # Chunking is for BERT to handle length limits.
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    
    # Handle NaN
    train_df = train_df.dropna(subset=['text', 'label_text'])
    test_df = test_df.dropna(subset=['text', 'label_text'])

    print(f"Train size: {len(train_df)}")
    print(f"Test size: {len(test_df)}")

    # 3. Model Pipeline (TF-IDF + LinearSVC)
    # This is a strong baseline for text classification.
    # Using LogisticRegression for probability output capability if needed later, but SVC is usually better F1.
    print("Initializing Pipeline (TF-IDF + LinearSVC)...")
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=5)),
        ('clf', LinearSVC(class_weight='balanced', random_state=42))
    ])

    # 4. Train
    print("Training baseline model...")
    pipeline.fit(train_df['text'], train_df['label_text'])

    # 5. Predict
    print("Evaluating on Test Set...")
    y_pred = pipeline.predict(test_df['text'])
    
    # 6. Metrics
    print("\nClassification Report:")
    report = classification_report(test_df['label_text'], y_pred)
    print(report)
    
    f1 = f1_score(test_df['label_text'], y_pred, average='macro')
    print(f"Macro F1-Score: {f1:.4f}")
    
    # Save results
    report_dir = os.path.join(ROOT_DIR, 'reports')
    os.makedirs(report_dir, exist_ok=True)
    out_file = os.path.join(report_dir, 'baseline_results.txt')
    
    with open(out_file, 'w') as f:
        f.write("Baseline Model: TF-IDF + LinearSVC\n")
        f.write("-" * 30 + "\n")
        f.write(report)
        f.write(f"\nMacro F1: {f1:.4f}\n")
        
    print(f"Results saved to {out_file}")

if __name__ == "__main__":
    main()

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
import os
import sys

def main():
    print("Starting Step 5: Semi-Supervised Experiments (H-1 Testing)...")
    
    # 1. Configs
    if os.path.basename(os.getcwd()) == 'src':
        ROOT_DIR = os.path.dirname(os.getcwd())
    else:
        ROOT_DIR = os.getcwd()
        
    PROCESSED_DIR = os.path.join(ROOT_DIR, 'data', 'processed')
    REPORT_DIR = os.path.join(ROOT_DIR, 'reports')
    os.makedirs(REPORT_DIR, exist_ok=True)
    
    # Files
    LABELED_PATH = os.path.join(PROCESSED_DIR, 'labeled_1k.csv')
    UNLABELED_PATH = os.path.join(PROCESSED_DIR, 'unlabeled_remainder.csv')
    TEST_PATH = os.path.join(PROCESSED_DIR, 'test.csv')
    
    if not os.path.exists(LABELED_PATH):
        print("Error: labeled_1k.csv not found. Run Step 3 first.")
        return

    # 2. Load Data
    print("Loading datasets...")
    df_labeled = pd.read_csv(LABELED_PATH).dropna(subset=['text', 'label_text'])
    df_unlabeled = pd.read_csv(UNLABELED_PATH).dropna(subset=['text'])
    df_test = pd.read_csv(TEST_PATH).dropna(subset=['text', 'label_text'])
    
    print(f"Labeled Set (L): {len(df_labeled)} samples")
    print(f"Unlabeled Set (U): {len(df_unlabeled)} samples")
    print(f"Test Set (T): {len(df_test)} samples")
    
    # 3. Vectorization (Common for both)
    print("Vectorizing text (TF-IDF)...")
    # Fitting vectorizer on L + U to ensure vocabulary covers everything (transductive setting assumption or just robust vocabulary)
    # Ideally fit on Train (L+U).
    all_train_text = pd.concat([df_labeled['text'], df_unlabeled['text']])
    
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=5)
    vectorizer.fit(all_train_text)
    
    X_labeled = vectorizer.transform(df_labeled['text'])
    y_labeled = df_labeled['label_text']
    
    X_unlabeled = vectorizer.transform(df_unlabeled['text'])
    # For SelfTraining in sklearn, unlabeled samples must have label -1
    y_unlabeled = np.full(X_unlabeled.shape[0], -1) 
    
    X_test = vectorizer.transform(df_test['text'])
    y_test = df_test['label_text']
    
    # ---------------------------------------------------------
    # EXPERIMENT A: Supervised Baseline (Limited Data)
    # Train only on L (1k samples)
    # ---------------------------------------------------------
    print("\n[Experiment A] Supervised Baseline (1k samples only)...")
    # Using SGDClassifier with log_loss (equivalent to Logistic Regression) for robustness
    clf_supervised = SGDClassifier(loss='log_loss', class_weight='balanced', random_state=42, max_iter=1000, n_jobs=-1)
    # CalibratedClassifierCV not strictly needed significantly if we just want reasonable F1, 
    # but for SelfTraining we need predict_proba. SGD with log_loss provides it.
    
    clf_supervised.fit(X_labeled, y_labeled)
    
    y_pred_sup = clf_supervised.predict(X_test)
    f1_sup = f1_score(y_test, y_pred_sup, average='macro')
    print(f"Supervised (1k) Macro F1: {f1_sup:.4f}")
    
    # ---------------------------------------------------------
    # EXPERIMENT B: Self-Training (Semi-Supervised)
    # Train on L + U (using pseudo-labels)
    # ---------------------------------------------------------
    print("\n[Experiment B] Self-Training (1k Labeled + ~16k Unlabeled)...")
    
    # Prepare combined data for SelfTrainingClassifier
    from scipy.sparse import vstack
    X_combined = vstack([X_labeled, X_unlabeled])
    
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_labeled_enc = le.fit_transform(y_labeled)
    
    # Check mapping
    print(f"Classes: {le.classes_}")
    
    # Create y_combined with -1 for unlabeled
    y_unlabeled_flag = np.full(len(df_unlabeled), -1)
    y_combined = np.concatenate([y_labeled_enc, y_unlabeled_flag])
    
    # Base classifier
    base_clf = SGDClassifier(loss='log_loss', class_weight='balanced', random_state=42, max_iter=1000, n_jobs=-1)
    
    self_training_clf = SelfTrainingClassifier(base_clf, threshold=0.90, verbose=True)
    
    print("Fitting Self-Training Classifier (this may take a moment)...")
    self_training_clf.fit(X_combined, y_combined)
    
    print(f"Transduction complete. Iterations: {self_training_clf.n_iter_}")
    
    # Evaluate
    y_pred_self_enc = self_training_clf.predict(X_test)
    y_pred_self = le.inverse_transform(y_pred_self_enc)
    
    f1_self = f1_score(y_test, y_pred_self, average='macro')
    print(f"Self-Training Macro F1: {f1_self:.4f}")
    
    # ---------------------------------------------------------
    # Report Generation
    # ---------------------------------------------------------
    res_path = os.path.join(REPORT_DIR, 'experiment_h1_results.txt')
    with open(res_path, 'w') as f:
        f.write("RELATORIO EXPERIMENTO H-1 (SEMI-SUPERVISIONADO)\n")
        f.write("===================================================\n")
        f.write(f"Dataset Total Treino (L+U): {len(df_labeled) + len(df_unlabeled)}\n")
        f.write(f"Dataset Rotulado (L): {len(df_labeled)} (Usado no Baseline)\n")
        f.write("-" * 40 + "\n")
        f.write(f"METRICA: F1-MACRO (Test Set n={len(df_test)})\n\n")
        
        f.write(f"1. Supervised Baseline (1k): {f1_sup:.4f}\n")
        f.write(f"2. Self-Training (1k + U):   {f1_self:.4f}\n")
        f.write("-" * 40 + "\n")
        
        delta = f1_self - f1_sup
        f.write(f"Ganho Relativo: {delta:+.4f}\n")
        
        target_met = f1_self >= 0.80
        f.write(f"Meta H-1 (>= 0.80): {'ATINGIDA' if target_met else 'NAO ATINGIDA'}\n\n")
        
        f.write("Detalhes do Baseline (1k):\n")
        f.write(classification_report(y_test, y_pred_sup))
        f.write("\nDetalhes do Self-Training:\n")
        f.write(classification_report(y_test, y_pred_self))
        
    print(f"\nResults saved to {res_path}")

if __name__ == "__main__":
    main()

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import os

def main():
    print("DEBUG STEP 05")
    
    if os.path.basename(os.getcwd()) == 'src':
        ROOT_DIR = os.path.dirname(os.getcwd())
    else:
        ROOT_DIR = os.getcwd()
        
    PROCESSED_DIR = os.path.join(ROOT_DIR, 'data', 'processed')
    LABELED_PATH = os.path.join(PROCESSED_DIR, 'labeled_1k.csv')
    
    df = pd.read_csv(LABELED_PATH).dropna(subset=['text', 'label_text'])
    print(f"Labeled shape: {df.shape}")
    print("Label counts:")
    print(df['label_text'].value_counts())
    
    vec = TfidfVectorizer(max_features=100)
    X = vec.fit_transform(df['text'].head(100))
    y = df['label_text'].head(100)
    
    print("Attempting minimal fit...")
    clf = LogisticRegression(class_weight='balanced', solver='liblinear')
    clf.fit(X, y)
    print("Minimal fit success.")

if __name__ == "__main__":
    main()

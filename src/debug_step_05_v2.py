import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import traceback
import sys

def main():
    try:
        print("DEBUG STEP 05 - V2")
        
        # Mock data to isolate from file/pandas issues
        print("Generating mock data...")
        texts = ["abc def"] * 50 + ["ghi jkl"] * 50 + ["mno pqr"] * 50
        labels = ["classA"] * 50 + ["classB"] * 50 + ["classC"] * 50
        
        vec = TfidfVectorizer(max_features=10)
        X = vec.fit_transform(texts)
        y = labels
        
        print("Fitting LogisticRegression (liblinear)...")
        clf = LogisticRegression(class_weight='balanced', solver='liblinear')
        clf.fit(X, y)
        print("Fit success with liblinear.")
        
    except Exception:
        traceback.print_exc(file=sys.stdout)

if __name__ == "__main__":
    main()

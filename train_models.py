import os
import re
import string
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB

nltk.download('stopwords', quiet=True)

DATASET_PATH = 'WELFakeDataset.csv'
MODELS_DIR = 'models'
os.makedirs(MODELS_DIR, exist_ok=True)

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words and len(w) > 2]
    return " ".join(words)

df = pd.read_csv(DATASET_PATH)

# ================= COMBINE TITLE + TEXT 
df['text'] = df['title'].fillna('') + " " + df['text'].fillna('')
df = df[['text', 'label']]
df['label'] = df['label'].astype(int)
df.dropna(inplace=True)

# ================= BALANCED DATA 
df_fake = df[df['label'] == 0].sample(n=750, random_state=42)
df_real = df[df['label'] == 1].sample(n=750, random_state=42)
df = pd.concat([df_fake, df_real]).sample(frac=1, random_state=42)

# ================= PREPROCESS =================
df['clean'] = df['text'].apply(preprocess)

X = df['clean']
y = df['label']

# ================= SPLIT =
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ================= MODELS =================
models = {
    "Logistic Regression": Pipeline([
        ('tfidf', TfidfVectorizer(max_features=1000)),
        ('clf', LogisticRegression(max_iter=200))
    ]),
    
    "Random Forest": Pipeline([
        ('tfidf', TfidfVectorizer(max_features=1000)),
        ('clf', RandomForestClassifier(n_estimators=100))
    ]),
    
    "Naive Bayes": Pipeline([
        ('tfidf', TfidfVectorizer(max_features=1000)),
        ('clf', MultinomialNB())
    ])
}

best_model = None
best_accuracy = 0
best_name = ""

results = {}

# ========== TRAIN =================
for name, model in models.items():
    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    train_acc = accuracy_score(y_train, model.predict(X_train))

    print(f"{name} Train Accuracy: {train_acc * 100:.2f}%")
    print(f"{name} Test Accuracy: {acc * 100:.2f}%")

    cm = confusion_matrix(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results[name] = {
        "accuracy": round(acc * 100, 2),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm.tolist()
    }

    print("Confusion Matrix:")
    print(cm)

    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_name = name

joblib.dump(best_model, os.path.join(MODELS_DIR, 'best_model.pkl'))

# ================= SAVE SUMMARY =================
summary = {
    "best_model": best_name,
    "best_accuracy": round(best_accuracy * 100, 2),
    "dataset": DATASET_PATH,
    "total_samples": len(df),
    "train_size": len(X_train),
    "test_size": len(X_test),
    "all_results": results
}

with open(os.path.join(MODELS_DIR, 'training_summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)

# ================= VISUALIZATION =================
model_names = list(results.keys())
accuracies = [results[m]["accuracy"] for m in model_names]
f1_scores = [results[m]["f1_score"] for m in model_names]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].bar(model_names, accuracies)
axes[0].set_title("Accuracy (%)")

axes[1].bar(model_names, f1_scores)
axes[1].set_title("F1 Score")

best_cm = results[best_name]["confusion_matrix"]

sns.heatmap(best_cm, annot=True, fmt='d', cmap='Blues',
            annot_kws={"color": "white"},
            xticklabels=["Fake", "Real"],
            yticklabels=["Fake", "Real"],
            ax=axes[2])

axes[2].set_title(f"Confusion Matrix ({best_name})")

plt.tight_layout()
plt.savefig(os.path.join(MODELS_DIR, "model_comparison.png"))
plt.close()

# ================= FINAL PRINT =================
print("\n✅ BEST MODEL:", best_name)
print("Accuracy:", best_accuracy * 100)
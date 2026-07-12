import os
import re
import string
import json
import joblib

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk

nltk.download('stopwords', quiet=True)

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

# ================= PREPROCESS =================
def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words and len(w) > 2]
    return " ".join(words)

# ================= ANALYZER =================
class TextAnalyzer:
    def __init__(self):
        model_path = os.path.join(MODELS_DIR, 'best_model.pkl')
        summary_path = os.path.join(MODELS_DIR, 'training_summary.json')

        if not os.path.exists(model_path):
            raise FileNotFoundError("Run train_models.py first")

        self.model = joblib.load(model_path)

        # Load summary safely
        if os.path.exists(summary_path):
            with open(summary_path) as f:
                self.summary = json.load(f)
        else:
            self.summary = {}

    def predict(self, text):
        clean = preprocess(text)
        pred = self.model.predict([clean])[0]

        # ================= PROBABILITY =================
        if hasattr(self.model, "predict_proba"):
            prob = self.model.predict_proba([clean])[0]
            fake_prob = float(prob[0])
            real_prob = float(prob[1])
        else:
            fake_prob = 0.5
            real_prob = 0.5

        # ================= VERDICT =================
        verdict = "REAL" if pred == 1 else "FAKE"

        # ================= CONFIDENCE =================
        confidence = max(fake_prob, real_prob)
        if confidence > 0.8:
            conf_label = "High"
        elif confidence > 0.6:
            conf_label = "Medium"
        else:
            conf_label = "Low"

        return {
            "verdict": verdict,
            "fake_probability": round(fake_prob, 3),
            "real_probability": round(real_prob, 3),
            "confidence": conf_label,

            # ✅ IMPORTANT ADDITIONS
            "model_accuracy": self.summary.get("best_accuracy", 0),
            "dataset_size": self.summary.get("total_samples", 0),

            # extra info
            "word_count": len(text.split()),
            "flags": ["Model-based prediction (no heuristic flags)"]
        }
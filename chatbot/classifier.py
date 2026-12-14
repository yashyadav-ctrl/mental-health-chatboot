"""
Intent classifier using TF-IDF + Logistic Regression.
"""

import json
import os
from typing import Any, Dict, Tuple

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .nlp import preprocess_text


class IntentClassifier:
    def __init__(self, intents_path: str, model_path: str = None, confidence_threshold: float = 0.30):
        self.intents_path = intents_path
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.pipeline: Pipeline = None
        self.intent_data: Dict[str, Any] = {}
        self._load_intents()
        self._train_or_load()

    def _load_intents(self) -> None:
        if not os.path.exists(self.intents_path):
            raise FileNotFoundError(f"Intents file not found: {self.intents_path}")
        with open(self.intents_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Build map: tag -> {patterns, responses}
        self.intent_data = {}
        for intent in data.get("intents", []):
            tag = intent.get("tag")
            if tag == "unknown":
                continue
            self.intent_data[tag] = {
                "patterns": intent.get("patterns", []),
                "responses": intent.get("responses", []),
            }
        # keep unknown responses
        for intent in data.get("intents", []):
            if intent.get("tag") == "unknown":
                self.unknown_responses = intent.get("responses", [
                    "I'm not sure I understood that. Could you say it in a different way?"
                ])
                break
        else:
            self.unknown_responses = ["I'm not sure I understood that. Could you say it in a different way?"]

    def _build_training_data(self):
        texts = []
        labels = []
        for tag, info in self.intent_data.items():
            for pattern in info.get("patterns", []):
                processed = preprocess_text(pattern)
                if processed.strip():
                    texts.append(processed)
                    labels.append(tag)
        return texts, labels

    def _train_or_load(self) -> None:
        # Try loading model if path exists
        if self.model_path and os.path.exists(self.model_path):
            try:
                self.pipeline = joblib.load(self.model_path)
                return
            except Exception:
                # fallback to retrain
                pass

        texts, labels = self._build_training_data()
        if len(texts) == 0:
            raise ValueError("No training data found in intents.json")

        # Build pipeline: TF-IDF + Logistic Regression
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ])
        self.pipeline.fit(texts, labels)

        # Save model if path provided
        if self.model_path:
            try:
                os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
                joblib.dump(self.pipeline, self.model_path)
            except Exception:
                # non-fatal
                pass

    def predict(self, message: str) -> Tuple[str, float]:
        """
        Predict intent for a raw message.
        Returns (intent_tag, confidence). If confidence < threshold or error, returns ('unknown', conf).
        """
        if not message or not message.strip():
            return ("unknown", 0.0)

        processed = preprocess_text(message)
        if not processed.strip():
            return ("unknown", 0.0)

        try:
            probs = self.pipeline.predict_proba([processed])[0]
            classes = self.pipeline.classes_
            best_idx = probs.argmax()
            best_conf = float(probs[best_idx])
            best_tag = classes[best_idx]

            if best_conf < self.confidence_threshold:
                return ("unknown", best_conf)
            return (best_tag, best_conf)
        except Exception:
            return ("unknown", 0.0)

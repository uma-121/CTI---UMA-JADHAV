import os
import joblib
import numpy as np

MODEL_PATH = os.path.join('models', 'model.joblib')


def extract_features(url, ip, email):
    """
    Converts raw input into numeric features for the model.
    Returns a 2D NumPy array.
    """
    url_len = len(url or '')
    ip_len = len(ip or '')
    email_len = len(email or '')
    return np.array([[url_len, ip_len, email_len]])


def predict_threat(features):
    """
    Predicts the probability of a threat using the trained model.
    If the model is missing, uses a simple heuristic.
    """
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        # For XGBoost or any classifier with predict_proba
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features)[0][1]  # Probability of label 1
            return float(proba)
        else:
            # fallback to direct prediction
            return float(model.predict(features)[0])
    
    # If no model exists, use a simple heuristic based on lengths
    url_len = features[0][0]
    email_len = features[0][2]
    heuristic_score = 0.01 * url_len + 0.02 * email_len
    return min(1.0, heuristic_score)  # cap at 1.0



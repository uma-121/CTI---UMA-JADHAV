import pandas as pd
import numpy as np
import joblib
import os
from xgboost import XGBClassifier  # Changed import

MODEL_PATH = os.path.join('models', 'model.joblib')

def train():
    data = []
    for i in range(500):
        url_len = np.random.randint(5, 200)
        ip_len = np.random.randint(7, 15)
        email_len = np.random.randint(20, 800)
        label = 1 if (url_len > 100 or email_len > 300) else 0
        data.append([url_len, ip_len, email_len, label])

    df = pd.DataFrame(data, columns=['url_len', 'ip_len', 'email_len', 'label'])
    X = df[['url_len', 'ip_len', 'email_len']]
    y = df['label']

    # Using XGBoost instead of GradientBoostingClassifier
    model = XGBClassifier(
        n_estimators=100,          # Number of trees
        use_label_encoder=False,   # Avoids label encoder warning
        eval_metric='logloss',     # Evaluation metric for binary classification
        random_state=42            # Ensures reproducibility
    )

    model.fit(X, y)

    os.makedirs('models', exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print('Saved model to', MODEL_PATH)

if __name__ == '__main__':
    train()


import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score

# 1. Data load karein
df = pd.read_csv('data/transactions.csv')
X = df.drop('is_fraud', axis=1)
y = df['is_fraud']

# Train aur Test split (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Unsupervised Anomaly Detector (Isolation Forest)
iso_forest = IsolationForest(contamination=0.01, random_state=42)
iso_forest.fit(X_train)

# Anomaly score ko naya feature banayein
X_train_hybrid = X_train.copy()
X_test_hybrid = X_test.copy()
X_train_hybrid['anomaly_score'] = iso_forest.decision_function(X_train)
X_test_hybrid['anomaly_score'] = iso_forest.decision_function(X_test)

# 3. Supervised Classifier (XGBoost)
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    eval_metric='logloss'
)
xgb_model.fit(X_train_hybrid, y_train)

# 4. Model Evaluation
y_pred = xgb_model.predict(X_test_hybrid)
y_prob = xgb_model.predict_proba(X_test_hybrid)[:, 1]

print("--- Model Performance Report ---")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")

# 5. Models save karein
os.makedirs('models', exist_ok=True)
joblib.dump(iso_forest, 'models/iso_forest.pkl')
joblib.dump(xgb_model, 'models/xgb_fraud_model.pkl')
print("Hybrid AI Models 'models/' folder mein save ho gaye!")
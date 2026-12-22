import pandas as pd
import numpy as np
import os

# Reproducibility ke liye seed set karein
np.random.seed(42)
n_samples = 10000

# Normal aur Fraud transactions ke liye synthetic features
data = {
    'transaction_amount': np.random.exponential(scale=120, size=n_samples),
    'time_since_last_tx': np.random.exponential(scale=3600, size=n_samples),
    'failed_login_attempts': np.random.poisson(lam=0.3, size=n_samples),
    'device_trust_score': np.random.uniform(0.1, 1.0, size=n_samples),
    'location_distance_km': np.random.exponential(scale=15, size=n_samples),
    'is_foreign_ip': np.random.choice([0, 1], size=n_samples, p=[0.92, 0.08]),
    'is_night_tx': np.random.choice([0, 1], size=n_samples, p=[0.8, 0.2])
}

df = pd.DataFrame(data)

# Fraud patterns define karein (High amount, failed logins, foreign IP, low device trust)
fraud_score = (
    (df['transaction_amount'] > 400).astype(int) * 2 +
    (df['failed_login_attempts'] >= 3).astype(int) * 3 +
    (df['device_trust_score'] < 0.3).astype(int) * 2 +
    (df['location_distance_km'] > 100).astype(int) * 2 +
    df['is_foreign_ip'] * 2 +
    df['is_night_tx'] * 1
)

# Top risky transactions ko Fraud (1) mark karein (~5% fraud rate)
df['is_fraud'] = (fraud_score >= 5).astype(int)

# Data folder mein CSV save karein
os.makedirs('data', exist_ok=True)
df.to_csv('data/transactions.csv', index=False)

print(f"Dataset successfully ban gaya! Total rows: {len(df)}")
print(f"Fraud cases: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.2f}%)")
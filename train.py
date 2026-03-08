import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

def generate_data(n_samples=1000):
    np.random.seed(42)
    # Generate random features
    fever = np.random.randint(0, 40, n_samples)
    cough = np.random.randint(0, 40, n_samples)
    headache = np.random.randint(0, 10, n_samples)
    diarrhea = np.random.randint(0, 10, n_samples)
    
    # Simple rule: High fever and high cough indicate high risk outbreak
    # The user test case is Fever: 25, Cough: 15 -> should map to High Risk
    risk_level = []
    for f, c in zip(fever, cough):
        if f >= 20 and c >= 10:
            risk_level.append(1) # High Risk
        else:
            risk_level.append(0) # Low Risk
            
    df = pd.DataFrame({
        'Fever': fever,
        'Cough': cough,
        'Headache': headache,
        'Diarrhea': diarrhea,
        'Risk': risk_level
    })
    return df

def train_model():
    print("Generating synthetic data...")
    df = generate_data()
    
    X = df[['Fever', 'Cough', 'Headache', 'Diarrhea']]
    y = df['Risk']
    
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Save the model
    joblib.dump(model, 'model.joblib')
    print("Model saved to model.joblib successfully.")

if __name__ == "__main__":
    train_model()

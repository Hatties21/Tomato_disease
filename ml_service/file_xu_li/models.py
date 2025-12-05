#models.py
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

def build_mlp(input_dim):
    model = Sequential([
        Dense(64, activation='relu', input_shape=(input_dim,)),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def train_and_evaluate_mlp(X_train, X_test, y_train, y_test, epochs=20, batch_size=32):
    mlp = build_mlp(X_train.shape[1])
    history = mlp.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_split=0.2, verbose=2)
    y_pred_prob = mlp.predict(X_test).flatten()
    y_pred = (y_pred_prob > 0.5).astype(int)
    print("MLP Accuracy:", accuracy_score(y_test, y_pred))
    print("MLP AUC-ROC:", roc_auc_score(y_test, y_pred_prob))
    return mlp

def train_and_evaluate_rf(X_train, X_test, y_train, y_test, n_estimators=100):
    print(f"X_train shape: {X_train.shape}")
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    print("Train labels distribution:", np.bincount(y_train))
    if len(np.unique(y_train)) < 2:
      raise ValueError("y_train must contain both classes 0 and 1 for binary classification.")
    rf.fit(X_train, y_train)
    y_pred_prob = rf.predict_proba(X_test)[:,1]
    y_pred = rf.predict(X_test)
    print("RF Accuracy:", accuracy_score(y_test, y_pred))
    print("RF AUC-ROC:", roc_auc_score(y_test, y_pred_prob))
    return rf

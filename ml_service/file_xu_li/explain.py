#explain.py
import shap
import pandas as pd
from ml_service.preprocessing import load_and_clean, split_and_scale
from models import train_and_evaluate_rf

def explain_rf():
    df = load_and_clean("data/diabetes.csv")
    X_train_np, X_test_np, y_train, y_test, scaler = split_and_scale(df)
    feature_names = df.drop("Outcome", axis=1).columns.tolist()
    X_train = pd.DataFrame(X_train_np, columns=feature_names)
    X_test  = pd.DataFrame(X_test_np, columns=feature_names)

    rf = train_and_evaluate_rf(X_train_np, X_test_np, y_train, y_test)

    # dùng explainer
    explainer = shap.Explainer(rf, X_train)
    shap_values = explainer(X_test, check_additivity=False)

    shap.summary_plot(shap_values, X_test)

if __name__ == "__main__":
    explain_rf()

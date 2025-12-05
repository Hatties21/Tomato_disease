from ml_service.preprocessing import load_and_clean, split_and_scale
from models import train_and_evaluate_mlp, train_and_evaluate_rf

if __name__ == "__main__":
    df = load_and_clean("data/diabetes.csv")
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df, 'Outcome')
    print("\n--- Training Random Forest ---")
    rf_model = train_and_evaluate_rf(X_train, X_test, y_train, y_test)
    print("\n--- Training MLP ---")
    mlp_model = train_and_evaluate_mlp(X_train, X_test, y_train, y_test)
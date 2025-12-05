#Clean Zero data.py
import pandas as pd

def load_and_clean(path):
    # Đọc file đã có header
    df = pd.read_csv(path, header=0)
    
    print("Columns:", df.columns.tolist())  # kiểm tra tên cột

    # Xử lý imputation
    cols = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]
    for c in cols:
        # Chuyển cột về numeric (để chắc chắn)
        df[c] = pd.to_numeric(df[c], errors='coerce')
        median = df.loc[df[c] != 0, c].median()
        df[c] = df[c].replace(0, median)

    return df

if __name__ == "__main__":
    df = load_and_clean("data/diabetes.csv")
    print("Zeros left:", (df[["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]]==0).sum().sum())

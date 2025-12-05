import pandas as pd

def load_and_clean_ckd_kaggle(path):
    df = pd.read_csv(path)
    if 'id' in df.columns:
        df = df.drop(columns=['id'])
    df['classification'] = df['classification'].replace({'ckd': 1, 'notckd': 0, 'ckd\t': 1})
    num_cols = ['age','bp','sg','al','su','bgr','bu','sc','sod','pot','hemo']
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].fillna(df[col].median())
    for col in ['pcv', 'wc', 'rc']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].fillna(df[col].median())
    # Sửa ở đây!
    cat_cols = [col for col in df.select_dtypes(include='object').columns if col != 'classification']
    df = pd.get_dummies(df, columns=cat_cols, dummy_na=True, drop_first=True)
    df = df[df['classification'].notna()]
    df['classification'] = df['classification'].astype(int)
    return df

# Test
df = load_and_clean_ckd_kaggle('C:/Do_An_Tot_Nghiep/data/kidney_disease.csv')
print(df.head())
print(df.info())

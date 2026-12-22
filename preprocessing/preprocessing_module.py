import pandas as pd

def load_data(path: str) -> pd.DataFrame:
    """Load raw dataset."""
    df = pd.read_csv(path)
    print(f"Loaded {df.shape[0]} rows x {df.shape[1]} columns")
    return df

def inspect_data(df: pd.DataFrame) -> None:
    """Show datatypes, missing values, and summary stats."""
    print("---Datatypes---")
    print(df.dtypes)
    print("\n---Missing values---")
    print(df.isna().sum())
    # print("\n---Summary stats---")
    # print(df.describe().T)
    print("\n---Categorical value counts---")
    for col in df.select_dtypes(include="object").columns:
        print(col, df[col].value_counts().to_dict())

def clean_smokes(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize smokes column: yes/1 -> 1, no/0 -> 0 in int."""
    df = df.copy()
    df["smokes"] = df["smokes"].astype(str).str.lower().map(
        {"yes": 1, "1": 1, "no": 0, "0": 0}
    )

    if df["smokes"].isna().any():
        raise ValueError("Unmapped values found in smokes column")

    df["smokes"] = df["smokes"].astype(int)
    print("smokes column normalized: ", df["smokes"].value_counts().to_dict())
    return df

def encode_gender(df: pd.DataFrame) -> pd.DataFrame:
    """Encode gender: M -> 1, F -> 0 in int."""
    df = df.copy()
    df["gender"] = df["gender"].map(
        {"M": 1, "F": 0}
    )

    if df["gender"].isna().any():
        raise ValueError("Unmapped values found in gender column")

    df["gender"] = df["gender"].astype(int)
    print("gender column encoded: ", df["gender"].value_counts().to_dict())
    return df

def impute_sleep(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing sleep hours column with the median."""
    df = df.copy()
    median_val = df["sleep_hours"].median()
    n_missing = df["sleep_hours"].isna().sum()
    df["sleep_hours"] = df["sleep_hours"].fillna(median_val)
    print(f"Imputed {n_missing} missing sleep hours column with median = {median_val}")
    return df

def validate_clean(df: pd.DataFrame) -> bool:
    """Validate the dataset is clean: no missing values and all numeric."""
    ok = True
    if df.isna().any().any():
        print("FAIL - Missing values remain:")
        print(df.isna().sum())
        ok = False

    non_numeric = df.select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        print("FAIL - Non-numeric columns remain:")
        print(non_numeric)
        ok = False

    if df.duplicated().any():
        print("FAIL - Duplicate rows found.")
        ok = False

    if ok:
        print("PASSED - No missing values, all numeric, and no duplicates column.")
    return ok

def save_cleaned(df: pd.DataFrame, path: str) -> None:
    """Save the cleaned dataset in csv."""
    df.to_csv(path, index=False)
    print(f"Saved cleaned dataset to {path} ({df.shape[0]} rows)")
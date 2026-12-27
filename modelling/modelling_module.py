import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix

def load_cleaned(path: str) -> pd.DataFrame:
    """Load cleaned dataset."""
    df = pd.read_csv(path)
    print(f"Loaded {df.shape[0]} rows x {df.shape[1]} columns")
    return df

def split_data(df: pd.DataFrame, label: str = "is_fit"):
    """Split into 70% training, 15% validation, 15% testing."""
    x = df.drop(columns=[label]) # all column except is_fit -> features
    y = df[label] # only is_fit column (the answer to predict) -> label

    # shuffle dataset, preserve label ratio, split 30% -> temp group, 70% -> training.
    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y, test_size=0.30, random_state=42, stratify=y 
    )

    # split temp group to 50/50 -> 15% validation, 15% test. 
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    print(f"Training: {len(x_train)} | Validation: {len(x_val)} | Testing: {len(x_test)}")
    return x_train, x_val, x_test, y_train, y_val, y_test

def scale_features(x_train, x_val, x_test):
    """Standardize features: Convert features value into same judge scale."""
    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train) # learn mean & std, then scale -> (value − mean) / std
    x_val_s = scaler.transform(x_val) # scale train mean & std
    x_test_s = scaler.transform(x_test) # scale train mean & std
    print("Features column scaled.")
    return x_train_s, x_val_s, x_test_s
    
def tune_decision_tree(x_train, x_val, y_train, y_val):
    """Try max_depth values on validation, return best."""
    best_depth, best_acc = None, -1
    for depth in [3, 5, 7, 10, None]:
        model = DecisionTreeClassifier(max_depth=depth, random_state=42)
        model.fit(x_train, y_train)
        acc = accuracy_score(y_val, model.predict(x_val))
        print(f"max_depth={depth} -> val accuracy {acc:.4f}")
        if acc > best_acc:
            best_acc, best_depth = acc, depth
    print(f"Best max_depth: {best_depth} (val accuracy {best_acc:.4f})")
    return best_depth
    
def tune_knn(x_train_s, x_val_s, y_train, y_val):
    """Try n_neighbors values on validation, return best k."""
    best_k, best_acc = None, -1
    for k in [3, 5, 7, 11]:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(x_train_s, y_train)
        acc = accuracy_score(y_val, model.predict(x_val_s))
        print(f"k={k} -> val accuracy {acc:.4f}")
        if acc > best_acc:
            best_acc, best_k = acc, k
    print(f"Best k: {best_k} (val accuracy {best_acc:.4f})")
    return best_k
    
def tune_random_forest(x_train, x_val, y_train, y_val):
    """Try n_estimators values on validation, return best."""
    best_n, best_acc = None, -1
    for n in [50, 100, 200]:
        model = RandomForestClassifier(n_estimators=n, random_state=42)
        model.fit(x_train, y_train)
        acc = accuracy_score(y_val, model.predict(x_val))
        print(f"n_estimators={n} -> val accuracy {acc:.4f}")
        if acc > best_acc:
            best_acc, best_n = acc, n
    print(f"Best n_estimators: {best_n} (val acc {best_acc:.4f})")
    return best_n

def train_decision_tree(x_train, y_train, max_depth):
    """Model 1: Decision Tree (no scaling)."""
    model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    model.fit(x_train, y_train)
    print("Decision Tree trained.")
    return model

def train_knn(x_train, y_train, n_neighbors):
    """Model 2: K-Nearest Neighbors (use scale_features)."""
    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(x_train, y_train)
    print("KNN trained.")
    return model

def train_random_forest(x_train, y_train, n_estimators):
    """Model 3: Random Forest (no scaling)."""
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    model.fit(x_train, y_train)
    print("Random Forest trained.")
    return model

def evaluate_model(model, x, y, name: str) -> dict:
    """Evaluate: accuracy, precision, confusion matrix."""
    y_pred = model.predict(x)
    acc = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred)
    cm = confusion_matrix(y, y_pred)

    print(f"--- {name} ---")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Confusion Matrix: \n{cm}")
    return {"name": name, "accuracy": acc, "precision": prec, "confusion_matrix": cm}
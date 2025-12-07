import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler

def preprocess(df):
    df = df.copy()

    # Drop useless features
    df = df.drop(["PassengerId", "Name", "Ticket", "Cabin"], axis=1)

    # Fill missing Age and Fare
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    # Fill Embarked missing
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    # Encode Sex, Embarked
    le_sex = LabelEncoder()
    le_emb = LabelEncoder()

    df["Sex"] = le_sex.fit_transform(df["Sex"])
    df["Embarked"] = le_emb.fit_transform(df["Embarked"])

    return df

# ------------ MAIN SCRIPT -------------
train = pd.read_csv("C:/projects/python/titanic_drama/data/train.csv")
test = pd.read_csv("C:/projects/python/titanic_drama/data/test.csv")

# Separate target
y_train = train["Survived"]

X_train = preprocess(train.drop("Survived", axis=1))
X_test = preprocess(test)

# Scale numeric features
scaler = StandardScaler()

# Fit only on train
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert to DataFrame to check NaN
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)

# Final clean: remove remaining NaN (should be none)
X_train_scaled = X_train_scaled.fillna(0)
X_test_scaled = X_test_scaled.fillna(0)

# Save
with open("preprocessed_train.pkl", "wb") as f:
    pickle.dump((X_train_scaled.values, y_train.values), f)

with open("preprocessed_test.pkl", "wb") as f:
    pickle.dump(X_test_scaled.values, f)

print("Preprocessing complete — NO NaN values remain!")

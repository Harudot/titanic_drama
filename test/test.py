# ------------------------------------------------------------
# TITANIC MACHINE LEARNING PIPELINE
# TF-IDF + StandardScaler + RandomForest + ALL MODELS
# ------------------------------------------------------------

import pandas as pd
import numpy as np
import pickle

# sklearn
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

# graphics
import seaborn as sns
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# 1) PREPROCESSING FUNCTION
# ------------------------------------------------------------

def preprocess(df):
    df = df.copy()

    # Extract Title from Name
    df["Title"] = df["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)

    # Fill missing numeric
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    # Fill Embarked
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    # Encode categorical
    df["Sex"] = LabelEncoder().fit_transform(df["Sex"])
    df["Embarked"] = LabelEncoder().fit_transform(df["Embarked"])

    return df


# ------------------------------------------------------------
# 2) LOAD DATA
# ------------------------------------------------------------

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

y_train = train["Survived"]

X_train = preprocess(train.drop("Survived", axis=1))
X_test  = preprocess(test)


# ------------------------------------------------------------
# 3) DEFINE FEATURE TYPES
# ------------------------------------------------------------

text_cols = ["Name", "Title"]

numeric_cols = [
    "Pclass", "Sex", "Age", "SibSp",
    "Parch", "Fare", "Embarked"
]


# ------------------------------------------------------------
# 4) TF-IDF + StandardScaler
# ------------------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        ("name_tfidf",  TfidfVectorizer(max_features=600), "Name"),
        ("title_tfidf", TfidfVectorizer(), "Title"),
        ("scale", StandardScaler(), numeric_cols)
    ]
)


# ------------------------------------------------------------
# 5) RANDOM FOREST PIPELINE
# ------------------------------------------------------------

rf_model = Pipeline([
    ("prep", preprocessor),
    ("rf", RandomForestClassifier(n_estimators=400,
                                random_state=42))
])


# ------------------------------------------------------------
# 6) TRAIN + ACCURACY
# ------------------------------------------------------------

rf_model.fit(X_train, y_train)

pred_train = rf_model.predict(X_train)

print("✅ RandomForest + TF-IDF Train Accuracy:",
      round(accuracy_score(y_train, pred_train),4))


# ------------------------------------------------------------
# 7) CONFUSION MATRIX HEATMAP
# ------------------------------------------------------------

cm = confusion_matrix(y_train, pred_train)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Random Forest Confusion Matrix")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.show()


# ------------------------------------------------------------
# 8) BASELINE RANDOM FOREST (no TF-IDF)
# ------------------------------------------------------------

baseline = RandomForestClassifier(n_estimators=400)
baseline.fit(X_train[numeric_cols], y_train)

baseline_pred = baseline.predict(X_train[numeric_cols])

print("📉 Baseline RF Accuracy (no TF-IDF):",
      round(accuracy_score(y_train, baseline_pred),4))

print("📈 Improvement:",
      round(accuracy_score(y_train, pred_train)
      - accuracy_score(y_train, baseline_pred),4))


# ------------------------------------------------------------
# 9) FEATURE IMPORTANCE
# ------------------------------------------------------------

rf = rf_model.named_steps["rf"]

feature_names = rf_model.named_steps["prep"]\
                        .get_feature_names_out()

fi = pd.DataFrame({
    "feature": feature_names,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False)

print("\nTOP IMPORTANT FEATURES:")
print(fi.head(20))


# ------------------------------------------------------------
# 10) TRAIN ALL MODELS WITH SAME PIPELINE
# ------------------------------------------------------------

models = {
    "LogisticRegression": LogisticRegression(max_iter=500),
    "KNN": KNeighborsClassifier(n_neighbors=7),
    "SVM": SVC(kernel="rbf"),
    "NaiveBayes": GaussianNB(),
    "NeuralNetwork": MLPClassifier(hidden_layer_sizes=(32,16),
                                 max_iter=800),
    "RandomForest": RandomForestClassifier(n_estimators=400)
}

results = {}

for name, model in models.items():

    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", model)
    ])

    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_train)

    results[name] = accuracy_score(y_train, pred)


# ------------------------------------------------------------
# 11) SHOW MODEL COMPARISON
# ------------------------------------------------------------

print("\n📊 MODEL ACCURACY COMPARISON (Train Data)")
for m,a in results.items():
    print(f"{m:20} : {a:.4f}")


# ------------------------------------------------------------
# 12) SAVE PREDICTIONS FOR KAGGLE
# ------------------------------------------------------------

pred_test = rf_model.predict(X_test)

pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Survived": pred_test
}).to_csv("rf_tfidf_submission.csv", index=False)

print("\n✅ Saved: rf_tfidf_submission.csv")

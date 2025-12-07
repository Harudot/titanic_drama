import pickle
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Load data
with open("preprocessed_train.pkl", "rb") as f:
    X_train, y_train = pickle.load(f)

with open("preprocessed_test.pkl", "rb") as f:
    X_test = pickle.load(f)

# Train model
model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)

# Evaluate on train
pred_train = model.predict(X_train)
print("Logistic Regression Train Accuracy:", accuracy_score(y_train, pred_train))

# ---- Confusion Matrix + Heatmap ----
cm = confusion_matrix(y_train, pred_train)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Logistic Regression -Heatmap (Train)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Predict on test
pred_test = model.predict(X_test)

# Save predictions
pd.DataFrame({"Survived": pred_test}).to_csv("logistic_regression_predictions.csv", index=False)

# Save model
with open("logistic_regression_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Saved: logistic_regression_predictions.csv")

import pickle
import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Load data
with open("preprocessed_train.pkl", "rb") as f:
    X_train, y_train = pickle.load(f)

with open("preprocessed_test.pkl", "rb") as f:
    X_test = pickle.load(f)

# Train model
model = SVC(kernel="rbf", probability=True)
model.fit(X_train, y_train)

# Train predictions
pred_train = model.predict(X_train)
print("SVM Train Accuracy:", accuracy_score(y_train, pred_train))

# ---- Confusion Matrix + Heatmap ----
cm = confusion_matrix(y_train, pred_train)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("SVM (RBF) - Heatmap (Train)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Test predictions
pred_test = model.predict(X_test)
pd.DataFrame({"Survived": pred_test}).to_csv("svm_predictions.csv", index=False)

# Save model
with open("svm_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Saved: svm_predictions.csv")

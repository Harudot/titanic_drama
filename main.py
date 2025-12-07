import tkinter as tk
from tkinter import messagebox
import pickle
import numpy as np


# ------------------------------------------------------
# Load all models
# ------------------------------------------------------

model_files = {
    "KNN": "C:/projects/python/titanic_drama/ML/knn/knn_model.pkl",
    "Logistic Regression": "C:/projects/python/titanic_drama/ML/logistic regression/logistic_regression_model.pkl",
    "Naive Bayes": "C:/projects/python/titanic_drama/ML/naive bayes/naive_bayes_model.pkl",
    "Neural Network": "C:/projects/python/titanic_drama/ML/neural network/neural_network_model.pkl",
    "Random Forest": "C:/projects/python/titanic_drama/ML/random forest/random_forest_model.pkl",
    "SVM": "C:/projects/python/titanic_drama/ML/svm/svm_model.pkl"
}

models = {}

for name, file in model_files.items():
    try:
        with open(file, "rb") as f:
            models[name] = pickle.load(f)
    except:
        print("Could not load", file)


# ------------------------------------------------------
# GUI
# ------------------------------------------------------

root = tk.Tk()
root.title("Titanic Survival Tester – All Models")
root.geometry("420x600")


def create_input(label):
    tk.Label(root, text=label).pack()
    entry = tk.Entry(root)
    entry.pack()
    return entry


# ------------------------------------------------------
# User Inputs
# ------------------------------------------------------

inp_class    = create_input("Pclass (1 First class (rich)/2 Second class/3 Third class (poor))")
inp_sex      = create_input("Sex (0 female / 1 male)")
inp_age      = create_input("Age")
inp_sibsp    = create_input("SibSp (brothers, sisters, spouses aboard the Titanic)")
inp_parch    = create_input("Parch (parents, children aboard the Titanic)")
inp_fare     = create_input("Fare (pounds)")
inp_embarked = create_input("Embarked (0=C(Cherbourg),1=Q(Queenstown),2=S(Southampton))")


# ------------------------------------------------------
# Predict ALL
# ------------------------------------------------------

def predict_all():

    try:
        data = np.array([[ 
            float(inp_class.get()),
            float(inp_sex.get()),
            float(inp_age.get()),
            float(inp_sibsp.get()),
            float(inp_parch.get()),
            float(inp_fare.get()),
            float(inp_embarked.get())
        ]])

        msg = ""

        for name, model in models.items():
            pred = model.predict(data)[0]
            msg += f"{name:20} → {'Survived ✅' if pred==1 else 'Died ❌'}\n"

        messagebox.showinfo("Prediction Results", msg)

    except Exception as e:
        messagebox.showerror("Error", "Invalid Input!")


# ------------------------------------------------------
# Buttons
# ------------------------------------------------------

tk.Button(root,
          text="Test All Models",
          command=predict_all,
          height=2,
          width=20).pack(pady=20)


# ------------------------------------------------------
# Start
# ------------------------------------------------------

root.mainloop()

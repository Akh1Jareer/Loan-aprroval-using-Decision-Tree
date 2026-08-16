from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

app = Flask(__name__)

# Same dataset and Decision Tree model as p1(8).py
data = {
    "Income": [25000, 45000, 30000, 60000, 80000, 35000, 90000, 28000,
               50000, 75000, 40000, 65000, 85000, 32000, 55000, 70000],
    "Credit_Score": [550, 700, 600, 750, 800, 620, 820, 580,
                     720, 780, 680, 760, 810, 590, 730, 770],
    "Loan_Amount": [200000, 300000, 250000, 400000, 500000, 300000, 600000, 250000,
                    350000, 450000, 300000, 400000, 500000, 250000, 350000, 400000],
    "Loan_Approved": [0, 1, 0, 1, 1, 0, 1, 0,
                      1, 1, 0, 1, 1, 0, 1, 1]
}

df = pd.DataFrame(data)

X = df[["Income", "Credit_Score", "Loan_Amount"]]
y = df["Loan_Approved"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    result_class = ""
    values = {"income": "", "credit": "", "loan": ""}

    if request.method == "POST":
        try:
            values["income"] = float(request.form["income"])
            values["credit"] = float(request.form["credit"])
            values["loan"] = float(request.form["loan"])

            applicant = pd.DataFrame({
                "Income": [values["income"]],
                "Credit_Score": [values["credit"]],
                "Loan_Amount": [values["loan"]]
            })

            prediction = model.predict(applicant)[0]

            if prediction == 1:
                result = "LOAN APPROVED ✓"
                result_class = "approved"
            else:
                result = "LOAN NOT APPROVED ✕"
                result_class = "rejected"

        except (ValueError, TypeError):
            result = "Please enter valid numbers."
            result_class = "error"

    return render_template(
        "index.html",
        result=result,
        result_class=result_class,
        values=values,
        accuracy=accuracy
    )

if __name__ == "__main__":
    app.run(debug=True)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Sample dataset
data = {
    "Income": [25000, 45000, 30000, 60000, 80000, 35000, 90000, 28000,
               50000, 75000, 40000, 65000, 85000, 32000, 55000, 70000],

    "Credit_Score": [550, 700, 600, 750, 800, 620, 820, 580,
                     720, 780, 680, 760, 810, 590, 730, 770],

    "Loan_Amount": [200000, 300000, 250000, 400000, 500000, 300000, 600000, 250000,
                    350000, 450000, 300000, 400000, 500000, 250000, 350000, 400000],

    # 0 = Not Approved, 1 = Approved
    "Loan_Approved": [0, 1, 0, 1, 1, 0, 1, 0,
                      1, 1, 0, 1, 1, 0, 1, 1]
}

df = pd.DataFrame(data)

# Features and target
X = df[["Income", "Credit_Score", "Loan_Amount"]]
y = df["Loan_Approved"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Create Decision Tree model
model = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("Loan Approval Prediction using Decision Tree")
print("---------------------------------------------")
print(f"Accuracy: {accuracy:.2f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Test a new applicant
new_applicant = pd.DataFrame({
    "Income": [60000],
    "Credit_Score": [740],
    "Loan_Amount": [350000]
})

prediction = model.predict(new_applicant)

if prediction[0] == 1:
    print("\nLoan Status: APPROVED ✅")
else:
    print("\nLoan Status: NOT APPROVED ❌")
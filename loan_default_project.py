# Loan Prediction Model

import pandas as pd #Data ko read aur handle karne ke liye (Excel/CSV type data).
import pickle# Model ko save karne ke liye (future me use kar sake).


from sklearn.model_selection import train_test_split #Data ko train aur test me divide karta hai.
from sklearn.metrics import accuracy_score  #Model kitna sahi predict kar raha hai wo measure karta hai.
from xgboost import XGBClassifier #Ye ek powerful boosting algorithm hai (XGBoost).
#Loan prediction jaise tabular data me bahut achha perform karta hai.


# ----------------------------
# Load dataset
# ----------------------------

df = pd.read_csv("loan_prediction.csv")

#Yaha tum CSV file ko dataframe me load kar rahe ho.

#DataFrame matlab table format me data.


# ----------------------------
# Handle missing values
# ----------------------------
#  Real world data me missing values hoti hi hai.
#  Median kyu use kiya?

# Median outliers se effect nahi hota.

# Income aur loan amount me outliers ho sakte hai.

# Isliye mean se better hota hai.

# Same logic ApplicantIncome, CoapplicantIncome aur Loan_Amount_Term ke liye.

# numeric columns
df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())
df["ApplicantIncome"] = df["ApplicantIncome"].fillna(df["ApplicantIncome"].median())
df["CoapplicantIncome"] = df["CoapplicantIncome"].fillna(df["CoapplicantIncome"].median())
df["Loan_Amount_Term"] = df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].median())


# Mode kyu?

# Mode = most frequent value

# Categorical me mean/median use nahi kar sakte

# Isliye sabse common value fill karte hai




# categorical columns
df["Gender"] = df["Gender"].fillna(df["Gender"].mode()[0])
df["Married"] = df["Married"].fillna(df["Married"].mode()[0])
df["Dependents"] = df["Dependents"].fillna(df["Dependents"].mode()[0])
df["Education"] = df["Education"].fillna(df["Education"].mode()[0])
df["Self_Employed"] = df["Self_Employed"].fillna(df["Self_Employed"].mode()[0])
df["Credit_History"] = df["Credit_History"].fillna(df["Credit_History"].mode()[0])
df["Property_Area"] = df["Property_Area"].fillna(df["Property_Area"].mode()[0])


# ----------------------------
# Convert target column
# ----------------------------

df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})

# Machine ko text samajh nahi aata.

# Isliye:

# Y → 1

# N → 0

# Ye binary classification ban gaya.

# remove ID column
df.drop("Loan_ID", axis=1, inplace=True)

# Loan_ID sirf unique number hai.
# Prediction me koi meaning nahi.
# Isliye remove kar diya.
# convert categorical to numeric


df = pd.get_dummies(df, drop_first=True)

# Machine Learning models sirf numbers samajhte hai.

# Example:
# Property_Area:

# Urban

# Rural

# Semiurban

# Convert ho jayega:

# Property_Area_Rural

# Property_Area_Semiurban

# drop_first=True isliye use kiya taaki dummy variable trap na aaye.


# ----------------------------
# Split data
# ----------------------------

X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

# X = input features

# y = output (loan approve ya reject)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y   # keeps class balance
)

# Explanation:

# 80% data training ke liye

# 20% testing ke liye

# random_state=42 → result same rahe har baar

# stratify=y → class balance maintain karta hai

# Agar 70% loan approve aur 30% reject hai,
# to train aur test dono me same ratio rahega.

# Ye important hai real ML projects me.






# ----------------------------
# Train model
# ----------------------------

model = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    random_state=42,
    eval_metric="logloss"
)


# Parameters Samjho:
#  n_estimators=300

# Kitne trees banenge.
# Zyada trees → better learning but slow training.

#  max_depth=5

# Har tree ki depth.
# Zyada depth → overfitting ka risk.

#  learning_rate=0.05

# Model kitni speed se seekhega.
# Kam learning rate → slow but stable learning.

#  eval_metric="logloss"

# Loss measure karne ke liye metric.



print("Training started...")
model.fit(X_train, y_train)

# Yaha model patterns seekh raha hai.

# Example:

# Agar credit_history = 1 → high chance approve

# Agar income kam aur loan amount zyada → reject chance




# ----------------------------
# Check accuracy
# ----------------------------

pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)

print("Accuracy:", round(accuracy * 100, 2), "%")

# Accuracy = kitne predictions sahi aaye.

# Example:
# Agar 100 me se 88 sahi aaye:
# Accuracy = 88%






# ----------------------------
# Save model
# ----------------------------

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(X.columns.tolist(), open("columns.pkl", "wb"))

print("Model saved successfully")




# Ye kyu important hai?

# Jab tum Streamlit ya Flask app banate ho:

# model.pkl → trained model

# columns.pkl → feature order maintain karne ke liye

# Agar column order match nahi hua to prediction galat aayega.
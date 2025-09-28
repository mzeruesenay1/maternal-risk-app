import pandas as pd
import sklearn
import joblib # save and load Python objects to disk
from sklearn.model_selection import train_test_split # split into training and testing sets
from sklearn.linear_model import LogisticRegression # train model using Logistic Regression
from sklearn.metrics import classification_report # view accuracy in a report
from sklearn.ensemble import RandomForestClassifier # train model using Random Forest


# Load Dataset
# .. goes back up folder
df = pd.read_csv("data/Maternal Health Risk Data Set.csv")

# Split dataset into X and Y 
X = df.drop("RiskLevel", axis=1) # axis=1 drops column, axis=0 drops row

y = df["RiskLevel"]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# View results report
print("Logistic Regression results: ")
print(classification_report(y_test, y_pred))

# Train Random Forest model
rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)

# Make predictions
rf_pred = rf_model.predict(X_test)

# View results report
print("Random Forest Results:")
print(classification_report(y_test, rf_pred))

# Save trained model
joblib.dump(rf_model, "maternal_risk_model.pkl")
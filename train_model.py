import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
import pickle

data = pd.read_csv("Training.csv")
data = data.loc[:, ~data.columns.str.contains("^Unnamed")]


# Separate features and target
X = data.drop("prognosis", axis=1)
y = data["prognosis"]

# Save symptom names (METADATA)
symptoms = X.columns.tolist()
with open("symptoms.pkl", "wb") as f:
    pickle.dump(symptoms, f)

# Handle missing values
imputer = SimpleImputer(strategy="most_frequent")
X = imputer.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
model = LogisticRegression(max_iter=3000, n_jobs=-1)
model.fit(X_train, y_train)

# Accuracy
pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, pred))

# Save model & imputer
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("imputer.pkl", "wb") as f:
    pickle.dump(imputer, f)

print("✅ model.pkl, imputer.pkl, symptoms.pkl created successfully")

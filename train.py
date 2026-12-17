import pandas as pd
import matplotlib.pyplot as plt
import joblib
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, recall_score

# --- Cell [3]: Setup and meet the data ---
dataset = fetch_ucirepo(id=519)

df = dataset.data.features.copy()
df["death_event"] = dataset.data.targets.iloc[:, 0].to_numpy()
df.columns = df.columns.str.lower()

print("Number of patients:", len(df))
print(df.head())

# --- Cell [4]: Explore the data (Boxplot) ---
df.boxplot(column="ejection_fraction", by="death_event")
plt.title("Ejection fraction and recorded outcome")
plt.suptitle("")
plt.xlabel("Death recorded: 0 = no, 1 = yes")
plt.ylabel("Ejection fraction (%)")
plt.savefig("ejection_fraction_boxplot.png")  # Saves chart as an image file
plt.close()

# --- Cell [5]: Prepare the data and train the model ---
features = ["age", "ejection_fraction", "serum_creatinine"]
X = df[features]
y = df["death_event"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

model.fit(X_train, y_train)

print("\nModel trained!")
print("Training patients:", len(X_train))
print("Testing patients:", len(X_test))

# --- Cell [6]: Evaluate the Model ---
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)
model_predictions = model.predict(X_test)

results = pd.DataFrame({
    "Model": ["Baseline", "Logistic regression"],
    "Accuracy": [
        accuracy_score(y_test, baseline_predictions),
        accuracy_score(y_test, model_predictions)
    ],
    "Recall": [
        recall_score(y_test, baseline_predictions, zero_division=0),
        recall_score(y_test, model_predictions, zero_division=0)
    ]
})

print("\nEvaluation Results:")
print(results.round(3))

# --- Export model for the web app ---
joblib.dump(model, "model.joblib")
print("\nSaved trained model to model.joblib")
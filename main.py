
import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# 1. Load dataset

print("Loading SMS dataset...")

data = pd.read_csv(
    "dataset/spam.csv",
    encoding="latin-1"
)

# Select required columns

data = data[["v1", "v2"]]

data.columns = ["label", "message"]

# Clean dataset

data = data.dropna()

data = data.drop_duplicates()

data["label"] = data["label"].str.strip().str.lower()
data["message"] = data["message"].astype(str).str.strip()

data = data[data["label"].isin(["ham", "spam"])]

print("\nDataset loaded successfully!")

print("Total messages:", len(data))

print("\nMessage distribution:")
print(data["label"].value_counts())


# 2. Separate features and target

X = data["message"]
y = data["label"]


# 3. Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 4. Define machine learning models

models = {

    "Naive Bayes": MultinomialNB(
        alpha=0.5
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Support Vector Machine": LinearSVC(
        random_state=42
    )
}


# 5. Train and evaluate models

results = []

best_model = None
best_f1 = -1
best_name = ""

os.makedirs("models", exist_ok=True)

for name, classifier in models.items():

    print("\n" + "=" * 60)
    print("Training:", name)
    print("=" * 60)

    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    max_features=10000,
                    sublinear_tf=True
                )
            ),
            (
                "classifier",
                classifier
            )
        ]
    )

    # Train model

    model.fit(X_train, y_train)

    # Predict test messages

    predictions = model.predict(X_test)

    # Calculate performance metrics

    accuracy = accuracy_score(
        y_test, predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    # Store results

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=["ham", "spam"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=["ham", "spam"]
        )
    )

    # Select best model using spam F1-score

    if f1 > best_f1:

        best_f1 = f1
        best_model = model
        best_name = name


# 6. Compare models

results_df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# 7. Save best model

joblib.dump(
    {
        "model": best_model,
        "name": best_name
    },
    "models/best_model.pkl"
)

print("\n" + "=" * 60)
print("BEST MODEL")
print("=" * 60)

print("Best Model:", best_name)
print("Best F1 Score:", round(best_f1, 4))

print("\nModel saved successfully!")


# 8. Display model comparison graph

results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
].plot(
    kind="bar",
    figsize=(10, 5)
)

plt.title("SMS Spam Detection - Model Comparison")
plt.ylabel("Score")
plt.xlabel("Machine Learning Models")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend()
plt.tight_layout()
plt.show()


# 9. Load saved model for prediction

saved_data = joblib.load(
    "models/best_model.pkl"
)

final_model = saved_data["model"]


# 10. Predict custom SMS messages

print("\n" + "=" * 60)
print("SMS SPAM DETECTION")
print("=" * 60)

while True:

    message = input(
        "\nEnter SMS message (or type 'exit' to stop): "
    )

    if message.lower().strip() == "exit":
        print("Program closed.")
        break

    if not message.strip():
        print("Please enter a valid message.")
        continue

    prediction = final_model.predict([message])[0]

    print("\nPrediction:")

    if prediction == "spam":
        print("WARNING: SPAM MESSAGE")

    else:
        print("MESSAGE IS LEGITIMATE (HAM)")

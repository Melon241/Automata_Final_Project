from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
import pandas as pd

# Load dataset
df = pd.read_csv("catboost_data.csv")

# Features and target
X = df.drop(columns=["label"])
y = df["label"]

# All columns except label are categorical
cat_features = list(range(X.shape[1]))

# Train / Validation split
X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create model
model = CatBoostClassifier(
    iterations=1000,
    learning_rate=0.05,
    depth=8,
    loss_function="Logloss",
    eval_metric="AUC",
    random_seed=42,
    verbose=50
)

# Train
model.fit(
    X_train,
    y_train,
    cat_features=cat_features,
    eval_set=(X_valid, y_valid),
    use_best_model=True
)

# Predict
pred_prob = model.predict_proba(X_valid)[:, 1]
pred = model.predict(X_valid)

print("Accuracy:", accuracy_score(y_valid, pred))
print("AUC:", roc_auc_score(y_valid, pred_prob))

# Save model
model.save_model("hero_predictor_test.cbm")

print("Model saved as hero_predictor.cbm")
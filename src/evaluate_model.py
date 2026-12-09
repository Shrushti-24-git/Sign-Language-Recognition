
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent.parent
METADATA_DIR = BASE_DIR / "dataset" / "metadata"
PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"

# Load trained model and class names
model = tf.keras.models.load_model(MODEL_DIR / "best_model.keras")
classes = np.load(MODEL_DIR / "classes.npy", allow_pickle=True)

# Load test metadata
df = pd.read_parquet(METADATA_DIR / "test.parquet")
df = df[df["include_50"] == True].copy()

X_test = []
y_test = []

for _, row in df.iterrows():
    path = (
        PROCESSED_DIR
        / "test"
        / Path(row["video_path"]).with_suffix(".npy")
    )

    if path.exists():
        landmarks = np.load(path)

        if landmarks.shape == (30, 126) and row["label"] in classes:
            X_test.append(landmarks)
            y_test.append(row["label"])

X_test = np.array(X_test, dtype=np.float32)
y_test = np.array(y_test)

# Predict signs
predictions = model.predict(X_test, verbose=0)
predicted_indices = np.argmax(predictions, axis=1)
predicted_labels = classes[predicted_indices]

# Classification report
print("\n===== CLASSIFICATION REPORT =====\n")

print(classification_report(
    y_test,
    predicted_labels,
    labels=classes,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    y_test,
    predicted_labels,
    labels=classes
)

print("Confusion Matrix Shape:", cm.shape)
print("Total Test Samples:", len(y_test))

# Save results
report = classification_report(
    y_test,
    predicted_labels,
    labels=classes,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    MODEL_DIR / "classification_report.csv"
)

np.save(MODEL_DIR / "confusion_matrix.npy", cm)

print("\nEvaluation completed!")
print("Report saved: models/classification_report.csv")
print("Confusion matrix saved: models/confusion_matrix.npy")

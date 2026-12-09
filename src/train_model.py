
import os
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Masking
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
METADATA_DIR = BASE_DIR / "dataset" / "metadata"
PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)


def load_split(split):
    df = pd.read_parquet(METADATA_DIR / f"{split}.parquet")
    df = df[df["include_50"] == True].copy()

    X, y = [], []

    for _, row in df.iterrows():
        file_path = (
            PROCESSED_DIR
            / split
            / Path(row["video_path"]).with_suffix(".npy")
        )

        if not file_path.exists():
            continue

        landmarks = np.load(file_path)

        if landmarks.shape == (30, 126):
            X.append(landmarks)
            y.append(row["label"])

    return np.array(X, dtype=np.float32), np.array(y)


print("Loading dataset...")

X_train, y_train = load_split("train")
X_val, y_val = load_split("val")
X_test, y_test = load_split("test")

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

# Encode labels using training classes
encoder = LabelEncoder()
y_train_encoded = encoder.fit_transform(y_train)

label_to_index = {
    label: index
    for index, label in enumerate(encoder.classes_)
}

y_val_encoded = np.array(
    [label_to_index[label] for label in y_val]
)

# Save class names
np.save(MODEL_DIR / "classes.npy", encoder.classes_)

print("Number of classes:", len(encoder.classes_))

# Build LSTM model
model = Sequential([
    Masking(mask_value=0.0, input_shape=(30, 126)),
    LSTM(64, return_sequences=True),
    Dropout(0.3),
    LSTM(64),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dense(len(encoder.classes_), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Training callbacks
callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    ),
    ModelCheckpoint(
        str(MODEL_DIR / "best_model.keras"),
        monitor="val_loss",
        save_best_only=True
    )
]

print("\nStarting model training...")

history = model.fit(
    X_train,
    y_train_encoded,
    validation_data=(X_val, y_val_encoded),
    epochs=60,
    batch_size=16,
    callbacks=callbacks,
    verbose=1
)

# Evaluate on test samples belonging to known classes
known_mask = np.isin(y_test, encoder.classes_)
X_test_known = X_test[known_mask]
y_test_known = y_test[known_mask]

y_test_encoded = encoder.transform(y_test_known)

print("\nEvaluating test dataset...")

test_loss, test_accuracy = model.evaluate(
    X_test_known,
    y_test_encoded,
    verbose=1
)

print(f"\nTest Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

print("\nTraining completed!")
print("Best model saved at:", MODEL_DIR / "best_model.keras")

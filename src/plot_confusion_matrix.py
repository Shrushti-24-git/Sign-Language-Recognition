
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Load saved confusion matrix and class names
cm = np.load(MODEL_DIR / "confusion_matrix.npy")
classes = np.load(MODEL_DIR / "classes.npy", allow_pickle=True)

# Create heatmap
plt.figure(figsize=(22, 18))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)

plt.title("Indian Sign Language - Confusion Matrix")
plt.xlabel("Predicted Sign")
plt.ylabel("Actual Sign")
plt.xticks(rotation=90, fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.tight_layout()

# Save visualization
output_path = MODEL_DIR / "confusion_matrix.png"
plt.savefig(output_path, dpi=300)
plt.show()

print("Confusion matrix saved at:", output_path)


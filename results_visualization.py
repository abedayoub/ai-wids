from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix


def visualize_results(X_test, y_test_encoded, le_target):
    artifacts_dir = Path(__file__).resolve().parent / "artifacts"
    model_path = artifacts_dir / "awid_rf_model.pkl"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python train_model.py` first."
        )
    rf_model = joblib.load(model_path)

    # 2. Predict on Test Set
    y_pred = rf_model.predict(X_test)

    # 3. Filter unseen classes
    mask = y_test_encoded != -1
    y_test_filtered = y_test_encoded[mask]
    y_pred_filtered = y_pred[mask]

    accuracy = accuracy_score(y_test_filtered, y_pred_filtered)
    print(f"Overall Accuracy: {accuracy * 100:.2f}%\n")

    target_names = [str(cls) for cls in le_target.classes_]
    print(
        classification_report(
            y_test_filtered, y_pred_filtered, target_names=target_names
        )
    )

    # 4. Visualize Confusion Matrix
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_test_filtered, y_pred_filtered)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
    )
    plt.title("Confusion Matrix - AWID-CLS-R Intrusion Detection")
    plt.ylabel("Actual Class")
    plt.xlabel("Predicted Class")
    plt.xticks(rotation=45)
    plt.show()

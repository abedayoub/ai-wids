import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from dataset_preprocessing import get_preprocessed_data


def train_and_save():

    # Get the artifacts directory where the script is located
    script_dir = Path(__file__).resolve().parent
    artifacts_dir = script_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fetch preprocessed data
    print("Fetching preprocessed data pipeline...")
    X_train, X_test, y_train, y_test_encoded, y_test, le_target, imputer, all_fields = (
        get_preprocessed_data()
    )

    # 2. Train Model
    print("Training the Random Forest Classifier...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)

    # 3. Save Artifacts
    print("Saving artifacts...")
    joblib.dump(rf_model, artifacts_dir / "awid_rf_model.pkl")
    joblib.dump(imputer, artifacts_dir / "awid_imputer.pkl")
    joblib.dump(le_target, artifacts_dir / "awid_le_target.pkl")
    joblib.dump(X_train.columns, artifacts_dir / "awid_feature_cols.pkl")
    joblib.dump([], artifacts_dir / "awid_cat_cols.pkl")  # Preserved for compatibility
    joblib.dump(
        all_fields, artifacts_dir / "awid_all_fields.pkl"
    )  # Save fields for the inference script
    print("All artifacts saved successfully!")

    return X_train, X_test, y_train, y_test_encoded, y_test, le_target, imputer


if __name__ == "__main__":
    train_and_save()

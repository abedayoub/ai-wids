from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def test_published_model_artifacts_load_and_predict():
    artifacts_dir = Path(__file__).resolve().parents[1] / "artifacts"
    model = joblib.load(artifacts_dir / "awid_rf_model.pkl")
    imputer = joblib.load(artifacts_dir / "awid_imputer.pkl")
    label_encoder = joblib.load(artifacts_dir / "awid_le_target.pkl")
    feature_columns = joblib.load(artifacts_dir / "awid_feature_cols.pkl")

    sample = pd.DataFrame(
        np.zeros((1, len(feature_columns))),
        columns=feature_columns,
    )
    transformed = pd.DataFrame(
        imputer.transform(sample),
        columns=feature_columns,
    )
    prediction = model.predict(transformed)
    predicted_label = label_encoder.inverse_transform(prediction)

    assert len(predicted_label) == 1
    assert predicted_label[0] in label_encoder.classes_

import numpy as np
import pandas as pd
import pytest

from dataset_preprocessing import df_downcast
from deauth_flooding_detector import (
    _build_tshark_command,
    _load_artifacts,
    deauth_detect,
)


def test_df_downcast_reduces_numeric_column_sizes():
    frame = pd.DataFrame(
        {
            "small_int": [1, 2, 3],
            "decimal": [1.25, 2.5, 3.75],
            "label": ["normal", "flooding", "normal"],
        }
    )

    result = df_downcast(frame)

    assert result["small_int"].dtype == np.int8
    assert result["decimal"].dtype == np.float32
    assert result["label"].tolist() == ["normal", "flooding", "normal"]


def test_tshark_command_quotes_fields_as_separate_arguments():
    command = _build_tshark_command("capture file.pcapng", ["wlan.fc.type", "wlan.sa"])

    assert command[:3] == ["tshark", "-r", "capture file.pcapng"]
    assert command[-4:] == ["-e", "wlan.fc.type", "-e", "wlan.sa"]
    assert "wlan.fc.type wlan.sa" not in command


def test_missing_artifacts_gives_training_guidance(tmp_path):
    with pytest.raises(FileNotFoundError, match="Run `python train_model.py` first"):
        _load_artifacts(tmp_path)


def test_missing_capture_fails_before_invoking_tshark(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "deauth_flooding_detector.shutil.which", lambda _: "/usr/bin/tshark"
    )

    with pytest.raises(FileNotFoundError, match="Packet capture does not exist"):
        deauth_detect(tmp_path / "missing.pcapng")


def test_missing_tshark_has_install_guidance(tmp_path, monkeypatch):
    capture = tmp_path / "capture.pcapng"
    capture.touch()
    monkeypatch.setattr("deauth_flooding_detector.shutil.which", lambda _: None)

    with pytest.raises(FileNotFoundError, match="Install Wireshark/tshark"):
        deauth_detect(capture)


def test_detection_extracts_predicts_and_returns_labels(tmp_path, monkeypatch):
    capture = tmp_path / "capture.pcapng"
    capture.touch()
    output = tmp_path / "nested" / "features.csv"
    fields = [f"field_{index}" for index in range(155)]
    fields[4] = "frame.time_delta"
    fields[5] = "frame.time_delta_displayed"
    fields[6] = "frame.time_relative"
    fields[7] = "frame.len"
    fields[8] = "frame.cap_len"
    fields[66] = "wlan.fc.subtype"
    fields[67] = "wlan.fc.type"
    fields[74] = "wlan.duration"

    class Imputer:
        def transform(self, frame):
            return frame.to_numpy(dtype=float)

    class Model:
        def predict(self, frame):
            return np.array([0])

    class LabelEncoder:
        def inverse_transform(self, values):
            return np.array(["flooding" for _ in values])

    monkeypatch.setattr(
        "deauth_flooding_detector._load_artifacts",
        lambda _: (Model(), Imputer(), LabelEncoder(), [4, 5, 6, 7, 8, 66, 74], fields),
    )
    monkeypatch.setattr(
        "deauth_flooding_detector.shutil.which", lambda _: "/usr/bin/tshark"
    )

    def fake_run(command, stdout, check, text):
        assert check is True
        assert text is True
        stdout.write(
            "frame.time_delta,frame.time_delta_displayed,frame.time_relative,"
            "frame.len,frame.cap_len,wlan.fc.subtype,wlan.fc.type,wlan.duration\n"
            "0.1,0.1,1.0,100,100,12,0,50\n"
        )

    monkeypatch.setattr("deauth_flooding_detector.subprocess.run", fake_run)

    result = deauth_detect(capture, output)

    assert output.is_file()
    assert result["Detected_Attack"].tolist() == ["flooding"]

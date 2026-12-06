import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import joblib


def _load_artifacts(artifacts_dir):
    artifact_names = (
        "awid_rf_model.pkl",
        "awid_imputer.pkl",
        "awid_le_target.pkl",
        "awid_feature_cols.pkl",
        "awid_all_fields.pkl",
    )
    missing = [name for name in artifact_names if not (artifacts_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing model artifacts in {artifacts_dir}: {', '.join(missing)}. "
            "Run `python train_model.py` first."
        )

    rf_model = joblib.load(artifacts_dir / "awid_rf_model.pkl")
    imputer = joblib.load(artifacts_dir / "awid_imputer.pkl")
    le_target = joblib.load(artifacts_dir / "awid_le_target.pkl")
    feature_cols = joblib.load(artifacts_dir / "awid_feature_cols.pkl")
    all_awid_fields = joblib.load(artifacts_dir / "awid_all_fields.pkl")
    return rf_model, imputer, le_target, feature_cols, all_awid_fields


def _build_tshark_command(pcap_file, fields):
    command = [
        "tshark",
        "-r",
        str(pcap_file),
        "-T",
        "fields",
        "-E",
        "header=y",
        "-E",
        "separator=,",
    ]
    for field in fields:
        command.extend(["-e", field])
    return command


def deauth_detect(pcap_file, csv_file=None):
    script_dir = Path(__file__).resolve().parent
    artifacts_dir = script_dir / "artifacts"
    pcap_file = Path(pcap_file)
    csv_file = (
        Path(csv_file)
        if csv_file is not None
        else artifacts_dir / "extracted_features.csv"
    )

    if not pcap_file.is_file():
        raise FileNotFoundError(f"Packet capture does not exist: {pcap_file}")
    if shutil.which("tshark") is None:
        raise FileNotFoundError(
            "`tshark` was not found. Install Wireshark/tshark and ensure it is on PATH."
        )

    print("Loading artifacts...")
    rf_model, imputer, le_target, feature_cols, all_awid_fields = _load_artifacts(
        artifacts_dir
    )

    # Define invalid fields
    invalid_fields = [
        "class",
        "wlan_mgt.tcprep.link_mrg",
        "wlan_mgt.tcprep.trsmt_pow",
        "wlan_mgt.rsn.capabilities.peerkey",
        "wlan_mgt.rsn.capabilities.mfpc",
        "wlan_mgt.rsn.capabilities.mfpr",
        "wlan_mgt.rsn.capabilities.gtksa_replay_counter",
        "wlan_mgt.rsn.capabilities.ptksa_replay_counter",
        "wlan_mgt.rsn.capabilities.no_pairwise",
        "wlan_mgt.rsn.capabilities.preauth",
        "wlan_mgt.rsn.akms.type",
        "wlan_mgt.rsn.akms.count",
        "wlan_mgt.rsn.pcs.count",
        "wlan_mgt.rsn.gcs.type",
        "wlan_mgt.rsn.version",
        "wlan_mgt.country_info.environment",
        "wlan_mgt.tim.bmapctl.offset",
        "wlan_mgt.tim.bmapctl.multicast",
        "wlan_mgt.tim.dtim_period",
        "wlan_mgt.tim.dtim_count",
        "wlan_mgt.ds.current_channel",
        "wlan_mgt.ssid",
        "wlan_mgt.tagged.all",
        "wlan_mgt.fixed.sequence",
        "wlan_mgt.fixed.fragment",
        "wlan_mgt.fixed.chanwidth",
        "wlan_mgt.fixed.htact",
        "wlan_mgt.fixed.category_code",
        "wlan_mgt.fixed.auth_seq",
        "wlan_mgt.fixed.auth.alg",
        "wlan_mgt.fixed.reason_code",
        "wlan_mgt.fixed.aid",
        "wlan_mgt.fixed.beacon",
        "wlan_mgt.fixed.timestamp",
        "wlan_mgt.fixed.status_code",
        "wlan_mgt.fixed.current_ap",
        "wlan_mgt.fixed.listen_ival",
        "wlan_mgt.fixed.capabilities.imm_blk_ack",
        "wlan_mgt.fixed.capabilities.del_blk_ack",
        "wlan_mgt.fixed.capabilities.dsss_ofdm",
        "wlan_mgt.fixed.capabilities.radio_measurement",
        "wlan_mgt.fixed.capabilities.apsd",
        "wlan_mgt.fixed.capabilities.short_slot_time",
        "wlan_mgt.fixed.capabilities.spec_man",
        "wlan_mgt.fixed.capabilities.agility",
        "wlan_mgt.fixed.capabilities.pbcc",
        "wlan_mgt.fixed.capabilities.preamble",
        "wlan_mgt.fixed.capabilities.privacy",
        "wlan_mgt.fixed.capabilities.cfpoll.ap",
        "wlan_mgt.fixed.capabilities.ibss",
        "wlan_mgt.fixed.capabilities.ess",
        "wlan.fcs_good",
        "wlan.bar.compressed.tidinfo",
        "wlan.ba.control.cbitmap",
        "wlan.ba.control.multitid",
        "wlan.bar.type",
        "radiotap.channel.type.quarter",
        "radiotap.channel.type.half",
        "radiotap.channel.type.sturbo",
        "radiotap.channel.type.gsm",
        "radiotap.channel.type.gfsk",
        "radiotap.channel.type.dynamic",
        "radiotap.channel.type.passive",
        "radiotap.channel.type.5ghz",
        "radiotap.channel.type.2ghz",
        "radiotap.channel.type.ofdm",
        "radiotap.channel.type.cck",
        "radiotap.channel.type.turbo",
        "radiotap.present.reserved",
        "frame.dlt",
    ]

    valid_fields = [f for f in all_awid_fields if f not in invalid_fields]

    print("1. Extracting packets with tshark...")
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_file, "w") as outfile:
        subprocess.run(
            _build_tshark_command(pcap_file, valid_fields),
            stdout=outfile,
            check=True,
            text=True,
        )

    print("2. Aligning features to AWID structure...")
    extracted_df = pd.read_csv(csv_file, low_memory=False)
    if extracted_df.empty:
        raise ValueError(f"No packets were extracted from {pcap_file}.")

    required_fields = {"wlan.fc.type", "wlan.fc.subtype"}
    missing_fields = required_fields.difference(extracted_df.columns)
    if missing_fields:
        raise ValueError(
            "The extracted capture is missing required fields: "
            + ", ".join(sorted(missing_fields))
        )

    df_new = pd.DataFrame(np.nan, index=range(len(extracted_df)), columns=range(155))

    for col in extracted_df.columns:
        if col in all_awid_fields:
            original_idx = all_awid_fields.index(col)
            col_data = extracted_df[col]
            if isinstance(col_data, pd.DataFrame):
                col_data = col_data.iloc[:, 0]
            df_new[original_idx] = col_data.to_numpy()

    X_new = df_new[feature_cols].copy()

    print("3. Preprocessing data (Coercing & Imputing)...")
    for col in feature_cols:
        if X_new[col].dtype == object:
            X_new[col] = X_new[col].astype(str).str.strip().str.split(",").str[0]
            X_new[col] = X_new[col].replace({"nan": np.nan, "None": np.nan, "": np.nan})
        X_new[col] = pd.to_numeric(X_new[col], errors="coerce")

    # Override ONLY the specific length and duration fields that modern tshark parses differently than the original 2015 AWID extraction tools.
    deauth_mask = X_new[66] == 12.0

    # 4: time_delta, 5: time_delta_displayed, 6: time_relative, 7: frame.len, 8: frame.cap_len, 74: wlan.duration
    tshark_artifact_keys = [
        "frame.time_delta",
        "frame.time_delta_displayed",
        "frame.time_relative",
        "frame.len",
        "frame.cap_len",
        "wlan.duration",
    ]

    # Dynamically find the integer column indices for these keys
    tshark_artifacts = [all_awid_fields.index(key) for key in tshark_artifact_keys]

    for f in tshark_artifacts:
        if f in X_new.columns:
            X_new[f] = X_new[f].astype(float)
            X_new.loc[deauth_mask, f] = 0.0

    X_new_imputed = pd.DataFrame(imputer.transform(X_new), columns=X_new.columns)

    print("4. Running Random Forest Intrusion Detection...")
    predictions = rf_model.predict(X_new_imputed)
    predicted_labels = le_target.inverse_transform(predictions)
    X_new_imputed["Detected_Attack"] = predicted_labels

    print("\n--- PCAP DETECTION SUMMARY ---")
    print(X_new_imputed["Detected_Attack"].value_counts())

    print("\n--- Summary Check ---")
    mask = (extracted_df["wlan.fc.type"] == 0) | (extracted_df["wlan.fc.type"] == "0")
    mask &= (extracted_df["wlan.fc.subtype"] == 12) | (
        extracted_df["wlan.fc.subtype"] == "12"
    )

    deauth_samples = X_new_imputed[mask.to_numpy()].copy()

    if len(deauth_samples) > 0:
        print(
            f"\nNormal Deauths: {len(deauth_samples[deauth_samples['Detected_Attack'] == 'normal'])}"
        )
        print(
            f"Flooding Deauths: {len(deauth_samples[deauth_samples['Detected_Attack'] == 'flooding'])}"
        )

    return X_new_imputed


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Classify packets in an offline Wi-Fi packet capture."
    )
    parser.add_argument(
        "pcap_file",
        type=Path,
        help="Path to a .pcap or .pcapng file you are authorized to analyze.",
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        help="Path for extracted packet fields (default: artifacts/extracted_features.csv).",
    )
    args = parser.parse_args(argv)
    deauth_detect(args.pcap_file, args.csv_output)


if __name__ == "__main__":
    main()

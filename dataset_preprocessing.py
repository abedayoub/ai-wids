import kagglehub
import os
import pandas as pd
import numpy as np
import gc
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
import warnings

warnings.filterwarnings("ignore")


def df_downcast(df):
    """Iterate through columns and downcast numeric types to save RAM."""
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != object:
            c_min, c_max = df[col].min(), df[col].max()
            if str(col_type)[:3] == "int":
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
            else:
                if (
                    c_min > np.finfo(np.float32).min
                    and c_max < np.finfo(np.float32).max
                ):
                    df[col] = df[col].astype(np.float32)
    return df


def get_preprocessed_data():
    """Downloads, cleans, and imputes the AWID dataset. Returns splits and artifacts."""
    print("Downloading dataset...")
    path = kagglehub.dataset_download("zhiqingcui/awidclsr")

    train_path = os.path.join(path, "AWID-CLS-R-Trn", "AWID-CLS-R-Trn", "1")
    test_path = os.path.join(path, "AWID-CLS-R-Tst", "AWID-CLS-R-Tst", "1")

    print("Loading and compressing Training & Testing data...")
    df_train = df_downcast(pd.read_csv(train_path, header=None, low_memory=False))
    df_test = df_downcast(pd.read_csv(test_path, header=None, low_memory=False))

    print("Cleaning data...")
    df_train.replace("?", np.nan, inplace=True)
    df_test.replace("?", np.nan, inplace=True)

    threshold = 0.5 * len(df_train)
    valid_columns = df_train.dropna(thresh=threshold, axis=1).columns

    all_awid_fields = [
        "frame.interface_id",
        "frame.dlt",
        "frame.offset_shift",
        "frame.time_epoch",
        "frame.time_delta",
        "frame.time_delta_displayed",
        "frame.time_relative",
        "frame.len",
        "frame.cap_len",
        "frame.marked",
        "frame.ignored",
        "radiotap.version",
        "radiotap.pad",
        "radiotap.length",
        "radiotap.present.tsft",
        "radiotap.present.flags",
        "radiotap.present.rate",
        "radiotap.present.channel",
        "radiotap.present.fhss",
        "radiotap.present.dbm_antsignal",
        "radiotap.present.dbm_antnoise",
        "radiotap.present.lock_quality",
        "radiotap.present.tx_attenuation",
        "radiotap.present.db_tx_attenuation",
        "radiotap.present.dbm_tx_power",
        "radiotap.present.antenna",
        "radiotap.present.db_antsignal",
        "radiotap.present.db_antnoise",
        "radiotap.present.rxflags",
        "radiotap.present.xchannel",
        "radiotap.present.mcs",
        "radiotap.present.ampdu",
        "radiotap.present.vht",
        "radiotap.present.reserved",
        "radiotap.present.rtap_ns",
        "radiotap.present.vendor_ns",
        "radiotap.present.ext",
        "radiotap.mactime",
        "radiotap.flags.cfp",
        "radiotap.flags.preamble",
        "radiotap.flags.wep",
        "radiotap.flags.frag",
        "radiotap.flags.fcs",
        "radiotap.flags.datapad",
        "radiotap.flags.badfcs",
        "radiotap.flags.shortgi",
        "radiotap.datarate",
        "radiotap.channel.freq",
        "radiotap.channel.type.turbo",
        "radiotap.channel.type.cck",
        "radiotap.channel.type.ofdm",
        "radiotap.channel.type.2ghz",
        "radiotap.channel.type.5ghz",
        "radiotap.channel.type.passive",
        "radiotap.channel.type.dynamic",
        "radiotap.channel.type.gfsk",
        "radiotap.channel.type.gsm",
        "radiotap.channel.type.sturbo",
        "radiotap.channel.type.half",
        "radiotap.channel.type.quarter",
        "radiotap.dbm_antsignal",
        "radiotap.antenna",
        "radiotap.rxflags.badplcp",
        "wlan.fc.type_subtype",
        "wlan.fc.version",
        "wlan.fc.type",
        "wlan.fc.subtype",
        "wlan.fc.ds",
        "wlan.fc.frag",
        "wlan.fc.retry",
        "wlan.fc.pwrmgt",
        "wlan.fc.moredata",
        "wlan.fc.protected",
        "wlan.fc.order",
        "wlan.duration",
        "wlan.ra",
        "wlan.da",
        "wlan.ta",
        "wlan.sa",
        "wlan.bssid",
        "wlan.frag",
        "wlan.seq",
        "wlan.bar.type",
        "wlan.ba.control.ackpolicy",
        "wlan.ba.control.multitid",
        "wlan.ba.control.cbitmap",
        "wlan.bar.compressed.tidinfo",
        "wlan.ba.bm",
        "wlan.fcs_good",
        "wlan_mgt.fixed.capabilities.ess",
        "wlan_mgt.fixed.capabilities.ibss",
        "wlan_mgt.fixed.capabilities.cfpoll.ap",
        "wlan_mgt.fixed.capabilities.privacy",
        "wlan_mgt.fixed.capabilities.preamble",
        "wlan_mgt.fixed.capabilities.pbcc",
        "wlan_mgt.fixed.capabilities.agility",
        "wlan_mgt.fixed.capabilities.spec_man",
        "wlan_mgt.fixed.capabilities.short_slot_time",
        "wlan_mgt.fixed.capabilities.apsd",
        "wlan_mgt.fixed.capabilities.radio_measurement",
        "wlan_mgt.fixed.capabilities.dsss_ofdm",
        "wlan_mgt.fixed.capabilities.del_blk_ack",
        "wlan_mgt.fixed.capabilities.imm_blk_ack",
        "wlan_mgt.fixed.listen_ival",
        "wlan_mgt.fixed.current_ap",
        "wlan_mgt.fixed.status_code",
        "wlan_mgt.fixed.timestamp",
        "wlan_mgt.fixed.beacon",
        "wlan_mgt.fixed.aid",
        "wlan_mgt.fixed.reason_code",
        "wlan_mgt.fixed.auth.alg",
        "wlan_mgt.fixed.auth_seq",
        "wlan_mgt.fixed.category_code",
        "wlan_mgt.fixed.htact",
        "wlan_mgt.fixed.chanwidth",
        "wlan_mgt.fixed.fragment",
        "wlan_mgt.fixed.sequence",
        "wlan_mgt.tagged.all",
        "wlan_mgt.ssid",
        "wlan_mgt.ds.current_channel",
        "wlan_mgt.tim.dtim_count",
        "wlan_mgt.tim.dtim_period",
        "wlan_mgt.tim.bmapctl.multicast",
        "wlan_mgt.tim.bmapctl.offset",
        "wlan_mgt.country_info.environment",
        "wlan_mgt.rsn.version",
        "wlan_mgt.rsn.gcs.type",
        "wlan_mgt.rsn.pcs.count",
        "wlan_mgt.rsn.akms.count",
        "wlan_mgt.rsn.akms.type",
        "wlan_mgt.rsn.capabilities.preauth",
        "wlan_mgt.rsn.capabilities.no_pairwise",
        "wlan_mgt.rsn.capabilities.ptksa_replay_counter",
        "wlan_mgt.rsn.capabilities.gtksa_replay_counter",
        "wlan_mgt.rsn.capabilities.mfpr",
        "wlan_mgt.rsn.capabilities.mfpc",
        "wlan_mgt.rsn.capabilities.peerkey",
        "wlan_mgt.tcprep.trsmt_pow",
        "wlan_mgt.tcprep.link_mrg",
        "wlan.wep.iv",
        "wlan.wep.key",
        "wlan.wep.icv",
        "wlan.tkip.extiv",
        "wlan.ccmp.extiv",
        "wlan.qos.tid",
        "wlan.qos.priority",
        "wlan.qos.eosp",
        "wlan.qos.ack",
        "wlan.qos.amsdupresent",
        "wlan.qos.buf_state_indicated",
        "wlan.qos.bit4",
        "wlan.qos.txop_dur_req",
        "wlan.qos.buf_state_indicated",
        "data.len",
        "class",
    ]

    env_indices = [i for i, name in enumerate(all_awid_fields) if "radiotap" in name]

    # Drop MAC addresses AND physical Environment features (radiotap)
    env_indices = [i for i, name in enumerate(all_awid_fields) if "radiotap" in name]

    # We are KEEPING the time and length artifacts this time
    mac_indices = [76, 77, 78, 79, 80]
    bad_indices = mac_indices + env_indices

    valid_columns = [col for col in valid_columns if col not in bad_indices]
    df_train = df_train[valid_columns]
    df_test = df_test[valid_columns]

    target_col = df_train.columns[-1]

    X_train = df_train.drop(columns=[target_col])
    y_train = df_train[target_col]
    X_test = df_test.drop(columns=[target_col])
    y_test = df_test[target_col]

    del df_train, df_test
    gc.collect()

    print("Fixing Data Types...")
    for col in X_train.columns:
        X_train[col] = pd.to_numeric(X_train[col], errors="coerce")
        X_test[col] = pd.to_numeric(X_test[col], errors="coerce")

    valid_numeric_cols = X_train.columns[X_train.notna().any()].tolist()
    X_train = X_train[valid_numeric_cols]
    X_test = X_test[valid_numeric_cols]

    print("Imputing missing values...")
    imputer = SimpleImputer(strategy="most_frequent")
    X_train_imputed = pd.DataFrame(
        imputer.fit_transform(X_train), columns=X_train.columns
    )
    X_test_imputed = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)

    print("Encoding target labels...")
    le_target = LabelEncoder()
    y_train_encoded = le_target.fit_transform(y_train.astype(str))
    y_test_encoded = y_test.map(
        lambda s: (
            le_target.transform([str(s)])[0] if str(s) in le_target.classes_ else -1
        )
    )

    del X_train, X_test
    gc.collect()

    return (
        X_train_imputed,
        X_test_imputed,
        y_train_encoded,
        y_test_encoded,
        y_test,
        le_target,
        imputer,
        all_awid_fields,
    )


if __name__ == "__main__":
    print("Preprocessing pipeline ready. Import `get_preprocessed_data` to use.")

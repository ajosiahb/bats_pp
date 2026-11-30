#!/usr/bin/env python
# coding: utf-8

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import BaseCrossValidator
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import os
import random
import json
from scipy.stats import pearsonr

SEED = 42
SEQ_LEN = 90
N_RUNS = 10

np.random.seed(SEED)
random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

from pathlib import Path

os.chdir(r"/sfs/gpfs/tardis/home/mpk9bp/BATS")

# create directories if they dont exist
Path("preds").mkdir(parents=True, exist_ok=True)
Path("models").mkdir(parents=True, exist_ok=True)
Path("tables").mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv('df_sets/bats_env_data.csv')

df.columns = ["Itime", "Imon", "Id", "Idstd", "ipp", "imld", "ipar", "ichl", "It", "ino3", "ipo4", "ipoc"]
df["rowid"] = range(1, len(df) + 1)
df["asinh_ipp"] = np.arcsinh(df["ipp"])

df= df.drop(columns="ipp")

# df = df.sample(frac=0.05, random_state = SEED) #Using a sample here to make sure the code works

# You can explore multiple datasets (e.g. with different predictors) by using the following list of datasets
datasets = {
    "A": df, # with chl and poc
    # "B": df_b, 
    # "C": df_c,
    # "D": df_d
}

# LSTM Functions

# Rolling time-series CV
class RollingTimeCV(BaseCrossValidator):
    def __init__(self, n_splits=5, val_size_ratio=0.176):
        self.n_splits = n_splits
        self.val_size_ratio = val_size_ratio

    def split(self, X, y=None, groups=None):
        n = len(X)
        val_size = int(self.val_size_ratio * n)
        split_points = np.linspace(
            int(n * 0.4),
            n - val_size,
            self.n_splits,
            dtype=int
        )

        for train_end in split_points:
            train_idx = np.arange(0, train_end)
            val_idx = np.arange(train_end, train_end + val_size)
            yield train_idx, val_idx

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

# Sequence creation
def create_sequences(data, seq_len):
    X, y = [], []

    for i in range(len(data) - seq_len):
        X.append(data[i:i + seq_len, :-1])
        y.append(data[i + seq_len, -1])

    return np.array(X), np.array(y)


# Build LSTM 1; Base: single lstm:

def build_lstm_1(
    units=128,
    dense_units=128,
    dropout_rate=0.3,
    n_features=None
):
    model = Sequential([
        Input(shape=(SEQ_LEN, n_features)),
        LSTM(units),
        Dense(dense_units, activation="relu"),
        Dropout(dropout_rate),
        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=[
            tf.keras.metrics.RootMeanSquaredError(name="rmse")
        ]
    )

    return model

# Build LSTM 2; standard stacked

def build_lstm_2(
    units=128,
    dense_units=128,
    dropout_rate=0.3,
    n_features=None
):
    model = Sequential([
        Input(shape=(SEQ_LEN, n_features)),
        LSTM(units, return_sequences=True),
        LSTM(units, return_sequences=True),
        LSTM(units),
        Dense(dense_units, activation="relu"),
        Dropout(dropout_rate),
        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=[
            tf.keras.metrics.RootMeanSquaredError(name="rmse")
        ]
    )

    return model

# Build LSTM 3; funnel, eg 256, 128, 64

def build_lstm_3(
    units=128,
    dense_units=128,
    dropout_rate=0.3,
    n_features=None
):
    model = Sequential([
        Input(shape=(SEQ_LEN, n_features)),
        LSTM(units, return_sequences=True),
        LSTM(units // 2, return_sequences=True),
        LSTM(units // 4),
        Dense(dense_units, activation="relu"),
        Dropout(dropout_rate),
        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=[
            tf.keras.metrics.RootMeanSquaredError(name="rmse")
        ]
    )

    return model

# Build LSTM 4; hourglass
def build_lstm_4(
    units=128,
    dense_units=128,
    dropout_rate=0.3,
    n_features=None
):
    model = Sequential([
        Input(shape=(SEQ_LEN, n_features)),
        LSTM(units, return_sequences=True),
        LSTM(units // 2, return_sequences=True),
        LSTM(units),
        Dense(dense_units, activation="relu"),
        Dropout(dropout_rate),
        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=[
            tf.keras.metrics.RootMeanSquaredError(name="rmse")
        ]
    )

    return model

## Now run LSTM 1
# (Instead of repeating this code four times, once for each structure, use a function here.)

for name, my_df in datasets.items():

    print(f"\n{'='*60}")
    print(f"LSTM on dataset {name}")
    print(f"{'='*60}")

    my_df = my_df.copy()

    # Model save paths
    model_dir = os.path.join("lstm_models", name)
    os.makedirs(model_dir, exist_ok=True)

    model_paths = [
        os.path.join(
            model_dir,
            f"lstm2_{name}_run_{i:02d}.keras"
        )
        for i in range(1, N_RUNS + 1)
    ]

    metadata_path = os.path.join(
        model_dir,
        f"lstm2_{name}_metadata.json"
    )

    # ------------------------------------------------------------
    # HOLD OUT FINAL 15% AS TEST
    # ------------------------------------------------------------
    
    my_df = my_df.copy()

    X = my_df.drop(columns=['asinh_ipp','Imon','rowid', 'Idstd'])
    y = my_df['asinh_ipp']

    # Hold out ONLY the final 15% as test
    test_size = int(0.15 * len(my_df))
    development_end = len(my_df) - test_size

    development_df = my_df.iloc[:development_end].copy()
    test_df = my_df.iloc[development_end:].copy()

    # Predictor columns
    feature_cols = [
        c for c in my_df.columns
        if c not in [
            'asinh_ipp','Imon','rowid', 'Idstd'
        ]
    ]

    all_cols = feature_cols + ['asinh_ipp']

    print(f"\nDevelopment: {len(development_df)}")
    print(f"Test: {len(test_df)}")

    # ------------------------------------------------------------
    # SCALE USING DEVELOPMENT PERIOD ONLY
    # ------------------------------------------------------------

    scaler = MinMaxScaler()

    development_raw = development_df[all_cols].values

    development_scaled = scaler.fit_transform(
        development_raw
    )

    # Create development sequences
    X_dev, y_dev = create_sequences(
        development_scaled,
        SEQ_LEN
    )

    print(f"\nDevelopment sequences: {len(X_dev)}")
    print(f"Sequence length: {SEQ_LEN}")

    # Convert scaled target back to original units
    def inverse_target(y_scaled):
        dummy = np.zeros(
            (len(y_scaled), len(all_cols))
        )

        dummy[:, -1] = np.asarray(
            y_scaled
        ).flatten()

        return scaler.inverse_transform(
            dummy
        )[:, -1]

    # ------------------------------------------------------------
    # CREATE TEST SEQUENCES
    # ------------------------------------------------------------

    # Use the final SEQ_LEN development observations as
    # historical context for the first test prediction
    test_context = pd.concat([
        development_df.iloc[-SEQ_LEN:][all_cols],
        test_df[all_cols]
    ])

    test_context_scaled = scaler.transform(
        test_context.values
    )

    X_test, y_test_scaled = create_sequences(
        test_context_scaled,
        SEQ_LEN
    )

    assert len(X_test) == len(test_df)

    y_test = inverse_target(y_test_scaled)
    y_dev_original = inverse_target(y_dev)

    # ------------------------------------------------------------
    # MODEL PARAMETERS
    # ------------------------------------------------------------

    params = {
        "units": 128,
        "dense_units": 32,
        "dropout_rate": 0.15
    }

    batch_size = 8

    # ------------------------------------------------------------
    # ROLLING CV
    print("\n" + "=" * 60)
    print("ROLLING CROSS-VALIDATION")
    print("=" * 60)

    rolling_cv = RollingTimeCV(
        n_splits=5,
        val_size_ratio=0.176
    )

    best_epochs = []

    for fold, (train_idx, val_idx) in enumerate(
        rolling_cv.split(X_dev, y_dev),
        start=1
    ):

        print(
            f"\nCV fold {fold}: "
            f"train={len(train_idx)}, "
            f"val={len(val_idx)}"
        )

        # Chronological early-stopping split within the
        # CV training data
        early_stop_size = int(
            0.15 * len(train_idx)
        )

        fit_idx = train_idx[:-early_stop_size]
        early_idx = train_idx[-early_stop_size:]

        # Clear previous model
        tf.keras.backend.clear_session()
        # Give each CV fold a reproducible seed
        tf.keras.utils.set_random_seed(
            SEED + fold
        )

        # Build ONE model for this fold
        lstm_cv = build_lstm_1(
            units=params["units"],
            dense_units=params["dense_units"],
            dropout_rate=params["dropout_rate"],
            n_features=X_dev.shape[2]
        )

        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        )

        # Train the single CV model
        history = lstm_cv.fit(
            X_dev[fit_idx],
            y_dev[fit_idx],
            validation_data=(
                X_dev[early_idx],
                y_dev[early_idx]
            ),
            epochs=100,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=0
        )

        # Determine the epoch with the lowest
        # early-stopping validation loss
        best_epoch = int(
            np.argmin(
                history.history["val_loss"]
            ) + 1
        )

        best_epochs.append(best_epoch)

        print(
            f"Best epoch for fold {fold}: "
            f"{best_epoch}"
        )

        # Delete CV model before moving to next fold
        del lstm_cv
        tf.keras.backend.clear_session()

    # ------------------------------------------------------------
    # SELECT FINAL NUMBER OF EPOCHS
    # ------------------------------------------------------------

    median_epochs = int(
        np.median(best_epochs)
    )

    print("\n" + "-" * 60)
    print("CV EPOCH SELECTION")
    print("-" * 60)

    print(f"Best epochs by fold: {best_epochs}")
    print(f"Median best epoch: {median_epochs}")
    metadata = {
        "dataset": name,
        "seq_len": SEQ_LEN,
        "n_runs": N_RUNS,
        "units": params["units"],
        "dense_units": params["dense_units"],
        "dropout_rate": params["dropout_rate"],
        "batch_size": batch_size,
        "median_epochs": median_epochs,
        "best_epochs_by_fold": best_epochs
    }

    with open(metadata_path, "w") as f:
        json.dump(
            metadata,
            f,
            indent=4
        )

    print(
        f"\nTraining metadata saved to: "
        f"{metadata_path}"
    )

    # ------------------------------------------------------------
    # TRAIN 10 FINAL MODELS
    #
    # Each model:
    # - uses the same parameters
    # - uses the same development period
    # - uses the same number of epochs
    # - has a different random seed
    #
    # These are the ONLY models used for the final
    # train/validation and test metrics.
    # ------------------------------------------------------------

    print("\n" + "=" * 60)
    print("TRAINING 10 FINAL LSTM MODELS")
    print("=" * 60)

    train_preds = []
    test_preds = []


    for i in range(N_RUNS):

        run_number = i + 1

        print(
            f"\nTraining final LSTM "
            f"run {run_number}/{N_RUNS}"
        )

        # Clear previous model
        tf.keras.backend.clear_session()

        # Different seed for each ensemble member
        # Starting at SEED + 1 so the final models
        # do not use the original CV seed
        run_seed = SEED + run_number

        tf.keras.utils.set_random_seed(
            run_seed
        )

        # Build final model
        lstm_final = build_lstm_1(
            units=params["units"],
            dense_units=params["dense_units"],
            dropout_rate=params["dropout_rate"],
            n_features=X_dev.shape[2]
        )

        # Train on the ENTIRE development period
        # using the median number of epochs selected
        # through rolling CV
        lstm_final.fit(
            X_dev,
            y_dev,
            epochs=median_epochs,
            batch_size=batch_size,
            verbose=0
        )

        # --------------------------------------------------------
        # PREDICTIONS
        # --------------------------------------------------------

        y_dev_pred_scaled = (
            lstm_final
            .predict(
                X_dev,
                verbose=0
            )
            .flatten()
        )

        y_test_pred_scaled = (
            lstm_final
            .predict(
                X_test,
                verbose=0
            )
            .flatten()
        )

        # Convert back to original units
        y_dev_pred = inverse_target(
            y_dev_pred_scaled
        )

        y_test_pred = inverse_target(
            y_test_pred_scaled
        )

        # Save predictions for ensemble averaging
        train_preds.append(y_dev_pred)
        test_preds.append(y_test_pred)


        # --------------------------------------------------------
        # SAVE MODEL
        # --------------------------------------------------------

        model_path = model_paths[i]

        lstm_final.save(
            model_path
        )

        print(
            f"Model saved to: "
            f"{model_path}"
        )

        del lstm_final
        tf.keras.backend.clear_session()

    print(
        "\nAll 10 LSTM models have been saved."
    )

    # ------------------------------------------------------------
    # AVERAGE PREDICTIONS ACROSS THE 10 MODELS
    # ------------------------------------------------------------

    avg_train_pred = np.mean(train_preds, axis=0)

    avg_test_pred = np.mean(test_preds, axis=0)

    # ------------------------------------------------------------
    # SAVE PREDICTIONS
    # ------------------------------------------------------------

    lstm_df_pred = my_df[
        [
            'rowid'
        ]
    ].copy()

    lstm_df_pred = lstm_df_pred.reset_index(drop=True)

    # Ensemble mean
    lstm_df_pred["LSTM_Pred_PP_mean"] = np.nan
    
    # Individual model predictions
    for run_number in range(1, N_RUNS + 1):
        lstm_df_pred[f"LSTM_Pred_PP_{run_number}"] = np.nan

    lstm_df_pred.loc
    lstm_df_pred["split"] = ""

    development_prediction_start = SEQ_LEN
    development_prediction_end = development_end

    # Development predictions start after the first SEQ_LEN
    # observations because those observations are used as
    # sequence context
    # Ensemble mean
    lstm_df_pred.loc[
        development_prediction_start:
        development_prediction_end - 1,
        "LSTM_Pred_PP_mean"
    ] = avg_train_pred
    
    # Individual model predictions
    for run_number in range(N_RUNS):
        lstm_df_pred.loc[
            development_prediction_start:
            development_prediction_end - 1,
            f"LSTM_Pred_PP_{run_number + 1}"
        ] = train_preds[run_number]

    lstm_df_pred.loc[
        :development_end - 1,
        "split"
    ] = "trainval"

    # Ensemble mean
    lstm_df_pred.loc[
        development_end:,
        "LSTM_Pred_PP_mean"
    ] = avg_test_pred
    
    # Individual model predictions
    for run_number in range(N_RUNS):
        lstm_df_pred.loc[
            development_end:,
            f"LSTM_Pred_PP_{run_number + 1}"
        ] = test_preds[run_number]

    lstm_df_pred.loc[
        development_end:,
        "split"
    ] = "test"

    os.makedirs(
        "preds",
        exist_ok=True
    )

    prediction_path = (
        f"preds/lstm1_{name}_pred.csv"
    )

    lstm_df_pred.to_csv(
        prediction_path,
        index=False
    )

    print(
        f"\nPredictions saved to: "
        f"{prediction_path}"
    )


## Now run LSTM 2

for name, my_df in datasets.items():

    print(f"\n{'='*60}")
    print(f"LSTM on dataset {name}")
    print(f"{'='*60}")

    my_df = my_df.copy()

    # Model save paths
    model_dir = os.path.join("lstm_models", name)
    os.makedirs(model_dir, exist_ok=True)

    model_paths = [
        os.path.join(
            model_dir,
            f"lstm3_{name}_run_{i:02d}.keras"
        )
        for i in range(1, N_RUNS + 1)
    ]

    metadata_path = os.path.join(
        model_dir,
        f"lstm3_{name}_metadata.json"
    )

    # ------------------------------------------------------------
    # HOLD OUT FINAL 15% AS TEST
    # ------------------------------------------------------------
    
    my_df = my_df.copy()

    X = my_df.drop(columns=['asinh_ipp','Imon','rowid', 'Idstd'])
    y = my_df['asinh_ipp']

    # Hold out ONLY the final 15% as test
    test_size = int(0.15 * len(my_df))
    development_end = len(my_df) - test_size

    development_df = my_df.iloc[:development_end].copy()
    test_df = my_df.iloc[development_end:].copy()

    # Predictor columns
    feature_cols = [
        c for c in my_df.columns
        if c not in [
            'asinh_ipp','Imon','rowid', 'Idstd'
        ]
    ]


    all_cols = feature_cols + ['asinh_ipp']

    print(f"\nDevelopment: {len(development_df)}")
    print(f"Test: {len(test_df)}")

    # ------------------------------------------------------------
    # SCALE USING DEVELOPMENT PERIOD ONLY
    # ------------------------------------------------------------

    scaler = MinMaxScaler()

    development_raw = development_df[all_cols].values

    development_scaled = scaler.fit_transform(
        development_raw
    )

    # Create development sequences
    X_dev, y_dev = create_sequences(
        development_scaled,
        SEQ_LEN
    )

    print(f"\nDevelopment sequences: {len(X_dev)}")
    print(f"Sequence length: {SEQ_LEN}")

    # Convert scaled target back to original units
    def inverse_target(y_scaled):
        dummy = np.zeros(
            (len(y_scaled), len(all_cols))
        )

        dummy[:, -1] = np.asarray(
            y_scaled
        ).flatten()

        return scaler.inverse_transform(
            dummy
        )[:, -1]

    # ------------------------------------------------------------
    # CREATE TEST SEQUENCES
    # ------------------------------------------------------------

    # Use the final SEQ_LEN development observations as
    # historical context for the first test prediction
    test_context = pd.concat([
        development_df.iloc[-SEQ_LEN:][all_cols],
        test_df[all_cols]
    ])

    test_context_scaled = scaler.transform(
        test_context.values
    )

    X_test, y_test_scaled = create_sequences(
        test_context_scaled,
        SEQ_LEN
    )

    assert len(X_test) == len(test_df)

    y_test = inverse_target(y_test_scaled)
    y_dev_original = inverse_target(y_dev)

    # ------------------------------------------------------------
    # MODEL PARAMETERS
    # ------------------------------------------------------------

    params = {
        "units": 128,
        "dense_units": 32,
        "dropout_rate": 0.15
    }

    batch_size = 8

    # ------------------------------------------------------------
    # ROLLING CV
    print("\n" + "=" * 60)
    print("ROLLING CROSS-VALIDATION")
    print("=" * 60)

    rolling_cv = RollingTimeCV(
        n_splits=5,
        val_size_ratio=0.176
    )

    best_epochs = []

    for fold, (train_idx, val_idx) in enumerate(
        rolling_cv.split(X_dev, y_dev),
        start=1
    ):

        print(
            f"\nCV fold {fold}: "
            f"train={len(train_idx)}, "
            f"val={len(val_idx)}"
        )

        # Chronological early-stopping split within the
        # CV training data
        early_stop_size = int(
            0.15 * len(train_idx)
        )

        fit_idx = train_idx[:-early_stop_size]
        early_idx = train_idx[-early_stop_size:]

        # Clear previous model
        tf.keras.backend.clear_session()
        # Give each CV fold a reproducible seed
        tf.keras.utils.set_random_seed(
            SEED + fold
        )

        # Build ONE model for this fold
        lstm_cv = build_lstm_2(
            units=params["units"],
            dense_units=params["dense_units"],
            dropout_rate=params["dropout_rate"],
            n_features=X_dev.shape[2]
        )

        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        )

        # Train the single CV model
        history = lstm_cv.fit(
            X_dev[fit_idx],
            y_dev[fit_idx],
            validation_data=(
                X_dev[early_idx],
                y_dev[early_idx]
            ),
            epochs=100,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=0
        )

        # Determine the epoch with the lowest
        # early-stopping validation loss
        best_epoch = int(
            np.argmin(
                history.history["val_loss"]
            ) + 1
        )

        best_epochs.append(best_epoch)

        print(
            f"Best epoch for fold {fold}: "
            f"{best_epoch}"
        )

        # Delete CV model before moving to next fold
        del lstm_cv
        tf.keras.backend.clear_session()

    # ------------------------------------------------------------
    # SELECT FINAL NUMBER OF EPOCHS
    # ------------------------------------------------------------

    median_epochs = int(
        np.median(best_epochs)
    )

    print("\n" + "-" * 60)
    print("CV EPOCH SELECTION")
    print("-" * 60)

    print(f"Best epochs by fold: {best_epochs}")
    print(f"Median best epoch: {median_epochs}")
    metadata = {
        "dataset": name,
        "seq_len": SEQ_LEN,
        "n_runs": N_RUNS,
        "units": params["units"],
        "dense_units": params["dense_units"],
        "dropout_rate": params["dropout_rate"],
        "batch_size": batch_size,
        "median_epochs": median_epochs,
        "best_epochs_by_fold": best_epochs
    }

    with open(metadata_path, "w") as f:
        json.dump(
            metadata,
            f,
            indent=4
        )

    print(
        f"\nTraining metadata saved to: "
        f"{metadata_path}"
    )

    # ------------------------------------------------------------
    # TRAIN 10 FINAL MODELS
    #
    # Each model:
    # - uses the same parameters
    # - uses the same development period
    # - uses the same number of epochs
    # - has a different random seed
    #
    # These are the ONLY models used for the final
    # train/validation and test metrics.
    # ------------------------------------------------------------

    print("\n" + "=" * 60)
    print("TRAINING 10 FINAL LSTM MODELS")
    print("=" * 60)

    train_preds = []
    test_preds = []


    for i in range(N_RUNS):

        run_number = i + 1

        print(
            f"\nTraining final LSTM "
            f"run {run_number}/{N_RUNS}"
        )

        # Clear previous model
        tf.keras.backend.clear_session()

        # Different seed for each ensemble member
        # Starting at SEED + 1 so the final models
        # do not use the original CV seed
        run_seed = SEED + run_number

        tf.keras.utils.set_random_seed(
            run_seed
        )

        # Build final model
        lstm_final = build_lstm_2(
            units=params["units"],
            dense_units=params["dense_units"],
            dropout_rate=params["dropout_rate"],
            n_features=X_dev.shape[2]
        )

        # Train on the ENTIRE development period
        # using the median number of epochs selected
        # through rolling CV
        lstm_final.fit(
            X_dev,
            y_dev,
            epochs=median_epochs,
            batch_size=batch_size,
            verbose=0
        )

        # --------------------------------------------------------
        # PREDICTIONS
        # --------------------------------------------------------

        y_dev_pred_scaled = (
            lstm_final
            .predict(
                X_dev,
                verbose=0
            )
            .flatten()
        )

        y_test_pred_scaled = (
            lstm_final
            .predict(
                X_test,
                verbose=0
            )
            .flatten()
        )

        # Convert back to original units
        y_dev_pred = inverse_target(
            y_dev_pred_scaled
        )

        y_test_pred = inverse_target(
            y_test_pred_scaled
        )

        # Save predictions for ensemble averaging
        train_preds.append(y_dev_pred)
        test_preds.append(y_test_pred)


        # --------------------------------------------------------
        # SAVE MODEL
        # --------------------------------------------------------

        model_path = model_paths[i]

        lstm_final.save(
            model_path
        )

        print(
            f"Model saved to: "
            f"{model_path}"
        )

        del lstm_final
        tf.keras.backend.clear_session()

    print(
        "\nAll 10 LSTM models have been saved."
    )

    # ------------------------------------------------------------
    # AVERAGE PREDICTIONS ACROSS THE 10 MODELS
    # ------------------------------------------------------------

    avg_train_pred = np.mean(train_preds, axis=0)

    avg_test_pred = np.mean(test_preds, axis=0)

    # ------------------------------------------------------------
    # SAVE PREDICTIONS
    # ------------------------------------------------------------

    lstm_df_pred = my_df[
        [
            'rowid'
        ]
    ].copy()

    lstm_df_pred = lstm_df_pred.reset_index(drop=True)

    # Ensemble mean
    lstm_df_pred["LSTM_Pred_PP_mean"] = np.nan
    
    # Individual model predictions
    for run_number in range(1, N_RUNS + 1):
        lstm_df_pred[f"LSTM_Pred_PP_{run_number}"] = np.nan

    lstm_df_pred.loc
    lstm_df_pred["split"] = ""

    development_prediction_start = SEQ_LEN
    development_prediction_end = development_end

    # Development predictions start after the first SEQ_LEN
    # observations because those observations are used as
    # sequence context
    # Ensemble mean
    lstm_df_pred.loc[
        development_prediction_start:
        development_prediction_end - 1,
        "LSTM_Pred_PP_mean"
    ] = avg_train_pred
    
    # Individual model predictions
    for run_number in range(N_RUNS):
        lstm_df_pred.loc[
            development_prediction_start:
            development_prediction_end - 1,
            f"LSTM_Pred_PP_{run_number + 1}"
        ] = train_preds[run_number]

    lstm_df_pred.loc[
        :development_end - 1,
        "split"
    ] = "trainval"

    # Ensemble mean
    lstm_df_pred.loc[
        development_end:,
        "LSTM_Pred_PP_mean"
    ] = avg_test_pred
    
    # Individual model predictions
    for run_number in range(N_RUNS):
        lstm_df_pred.loc[
            development_end:,
            f"LSTM_Pred_PP_{run_number + 1}"
        ] = test_preds[run_number]

    lstm_df_pred.loc[
        development_end:,
        "split"
    ] = "test"

    os.makedirs(
        "preds",
        exist_ok=True
    )

    prediction_path = (
        f"preds/lstm2_{name}_pred.csv"
    )

    lstm_df_pred.to_csv(
        prediction_path,
        index=False
    )

    print(
        f"\nPredictions saved to: "
        f"{prediction_path}"
    )

## Now run LSTM 3

for name, my_df in datasets.items():

    print(f"\n{'='*60}")
    print(f"LSTM on dataset {name}")
    print(f"{'='*60}")

    my_df = my_df.copy()

    # Model save paths
    model_dir = os.path.join("lstm_models", name)
    os.makedirs(model_dir, exist_ok=True)

    model_paths = [
        os.path.join(
            model_dir,
            f"lstm4_{name}_run_{i:02d}.keras"
        )
        for i in range(1, N_RUNS + 1)
    ]

    metadata_path = os.path.join(
        model_dir,
        f"lstm4_{name}_metadata.json"
    )

    # ------------------------------------------------------------
    # HOLD OUT FINAL 15% AS TEST
    # ------------------------------------------------------------
    
    my_df = my_df.copy()

    X = my_df.drop(columns=['asinh_ipp','Imon','rowid', 'Idstd'])
    y = my_df['asinh_ipp']

    # Hold out ONLY the final 15% as test
    test_size = int(0.15 * len(my_df))
    development_end = len(my_df) - test_size

    development_df = my_df.iloc[:development_end].copy()
    test_df = my_df.iloc[development_end:].copy()

    # Predictor columns
    feature_cols = [
        c for c in my_df.columns
        if c not in [
            'asinh_ipp','Imon','rowid', 'Idstd'
        ]
    ]

    all_cols = feature_cols + ['asinh_ipp']

    print(f"\nDevelopment: {len(development_df)}")
    print(f"Test: {len(test_df)}")

    # ------------------------------------------------------------
    # SCALE USING DEVELOPMENT PERIOD ONLY
    # ------------------------------------------------------------

    scaler = MinMaxScaler()

    development_raw = development_df[all_cols].values

    development_scaled = scaler.fit_transform(
        development_raw
    )

    # Create development sequences
    X_dev, y_dev = create_sequences(
        development_scaled,
        SEQ_LEN
    )

    print(f"\nDevelopment sequences: {len(X_dev)}")
    print(f"Sequence length: {SEQ_LEN}")

    # Convert scaled target back to original units
    def inverse_target(y_scaled):
        dummy = np.zeros(
            (len(y_scaled), len(all_cols))
        )

        dummy[:, -1] = np.asarray(
            y_scaled
        ).flatten()

        return scaler.inverse_transform(
            dummy
        )[:, -1]

    # ------------------------------------------------------------
    # CREATE TEST SEQUENCES
    # ------------------------------------------------------------

    # Use the final SEQ_LEN development observations as
    # historical context for the first test prediction
    test_context = pd.concat([
        development_df.iloc[-SEQ_LEN:][all_cols],
        test_df[all_cols]
    ])

    test_context_scaled = scaler.transform(
        test_context.values
    )

    X_test, y_test_scaled = create_sequences(
        test_context_scaled,
        SEQ_LEN
    )

    assert len(X_test) == len(test_df)

    y_test = inverse_target(y_test_scaled)
    y_dev_original = inverse_target(y_dev)

    # ------------------------------------------------------------
    # MODEL PARAMETERS
    # ------------------------------------------------------------

    params = {
        "units": 128,
        "dense_units": 32,
        "dropout_rate": 0.15
    }

    batch_size = 8

    # ------------------------------------------------------------
    # ROLLING CV
    print("\n" + "=" * 60)
    print("ROLLING CROSS-VALIDATION")
    print("=" * 60)

    rolling_cv = RollingTimeCV(
        n_splits=5,
        val_size_ratio=0.176
    )

    best_epochs = []

    for fold, (train_idx, val_idx) in enumerate(
        rolling_cv.split(X_dev, y_dev),
        start=1
    ):

        print(
            f"\nCV fold {fold}: "
            f"train={len(train_idx)}, "
            f"val={len(val_idx)}"
        )

        # Chronological early-stopping split within the
        # CV training data
        early_stop_size = int(
            0.15 * len(train_idx)
        )

        fit_idx = train_idx[:-early_stop_size]
        early_idx = train_idx[-early_stop_size:]

        # Clear previous model
        tf.keras.backend.clear_session()
        # Give each CV fold a reproducible seed
        tf.keras.utils.set_random_seed(
            SEED + fold
        )

        # Build ONE model for this fold
        lstm_cv = build_lstm_3(
            units=params["units"],
            dense_units=params["dense_units"],
            dropout_rate=params["dropout_rate"],
            n_features=X_dev.shape[2]
        )

        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        )

        # Train the single CV model
        history = lstm_cv.fit(
            X_dev[fit_idx],
            y_dev[fit_idx],
            validation_data=(
                X_dev[early_idx],
                y_dev[early_idx]
            ),
            epochs=100,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=0
        )

        # Determine the epoch with the lowest
        # early-stopping validation loss
        best_epoch = int(
            np.argmin(
                history.history["val_loss"]
            ) + 1
        )

        best_epochs.append(best_epoch)

        print(
            f"Best epoch for fold {fold}: "
            f"{best_epoch}"
        )

        # Delete CV model before moving to next fold
        del lstm_cv
        tf.keras.backend.clear_session()

    # ------------------------------------------------------------
    # SELECT FINAL NUMBER OF EPOCHS
    # ------------------------------------------------------------

    median_epochs = int(
        np.median(best_epochs)
    )

    print("\n" + "-" * 60)
    print("CV EPOCH SELECTION")
    print("-" * 60)

    print(f"Best epochs by fold: {best_epochs}")
    print(f"Median best epoch: {median_epochs}")
    metadata = {
        "dataset": name,
        "seq_len": SEQ_LEN,
        "n_runs": N_RUNS,
        "units": params["units"],
        "dense_units": params["dense_units"],
        "dropout_rate": params["dropout_rate"],
        "batch_size": batch_size,
        "median_epochs": median_epochs,
        "best_epochs_by_fold": best_epochs
    }

    with open(metadata_path, "w") as f:
        json.dump(
            metadata,
            f,
            indent=4
        )

    print(
        f"\nTraining metadata saved to: "
        f"{metadata_path}"
    )

    # ------------------------------------------------------------
    # TRAIN 10 FINAL MODELS
    #
    # Each model:
    # - uses the same parameters
    # - uses the same development period
    # - uses the same number of epochs
    # - has a different random seed
    #
    # These are the ONLY models used for the final
    # train/validation and test metrics.
    # ------------------------------------------------------------

    print("\n" + "=" * 60)
    print("TRAINING 10 FINAL LSTM MODELS")
    print("=" * 60)

    train_preds = []
    test_preds = []


    for i in range(N_RUNS):

        run_number = i + 1

        print(
            f"\nTraining final LSTM "
            f"run {run_number}/{N_RUNS}"
        )

        # Clear previous model
        tf.keras.backend.clear_session()

        # Different seed for each ensemble member
        # Starting at SEED + 1 so the final models
        # do not use the original CV seed
        run_seed = SEED + run_number

        tf.keras.utils.set_random_seed(
            run_seed
        )

        # Build final model
        lstm_final = build_lstm_3(
            units=params["units"],
            dense_units=params["dense_units"],
            dropout_rate=params["dropout_rate"],
            n_features=X_dev.shape[2]
        )

        # Train on the ENTIRE development period
        # using the median number of epochs selected
        # through rolling CV
        lstm_final.fit(
            X_dev,
            y_dev,
            epochs=median_epochs,
            batch_size=batch_size,
            verbose=0
        )

        # --------------------------------------------------------
        # PREDICTIONS
        # --------------------------------------------------------

        y_dev_pred_scaled = (
            lstm_final
            .predict(
                X_dev,
                verbose=0
            )
            .flatten()
        )

        y_test_pred_scaled = (
            lstm_final
            .predict(
                X_test,
                verbose=0
            )
            .flatten()
        )

        # Convert back to original units
        y_dev_pred = inverse_target(
            y_dev_pred_scaled
        )

        y_test_pred = inverse_target(
            y_test_pred_scaled
        )

        # Save predictions for ensemble averaging
        train_preds.append(y_dev_pred)
        test_preds.append(y_test_pred)


        # --------------------------------------------------------
        # SAVE MODEL
        # --------------------------------------------------------

        model_path = model_paths[i]

        lstm_final.save(
            model_path
        )

        print(
            f"Model saved to: "
            f"{model_path}"
        )

        del lstm_final
        tf.keras.backend.clear_session()

    print(
        "\nAll 10 LSTM models have been saved."
    )

    # ------------------------------------------------------------
    # AVERAGE PREDICTIONS ACROSS THE 10 MODELS
    # ------------------------------------------------------------

    avg_train_pred = np.mean(train_preds, axis=0)

    avg_test_pred = np.mean(test_preds, axis=0)

    # ------------------------------------------------------------
    # SAVE PREDICTIONS
    # ------------------------------------------------------------

    lstm_df_pred = my_df[
        [
            'rowid'
        ]
    ].copy()

    lstm_df_pred = lstm_df_pred.reset_index(drop=True)

    # Ensemble mean
    lstm_df_pred["LSTM_Pred_PP_mean"] = np.nan
    
    # Individual model predictions
    for run_number in range(1, N_RUNS + 1):
        lstm_df_pred[f"LSTM_Pred_PP_{run_number}"] = np.nan

    lstm_df_pred.loc
    lstm_df_pred["split"] = ""

    development_prediction_start = SEQ_LEN
    development_prediction_end = development_end

    # Development predictions start after the first SEQ_LEN
    # observations because those observations are used as
    # sequence context
    # Ensemble mean
    lstm_df_pred.loc[
        development_prediction_start:
        development_prediction_end - 1,
        "LSTM_Pred_PP_mean"
    ] = avg_train_pred
    
    # Individual model predictions
    for run_number in range(N_RUNS):
        lstm_df_pred.loc[
            development_prediction_start:
            development_prediction_end - 1,
            f"LSTM_Pred_PP_{run_number + 1}"
        ] = train_preds[run_number]


    lstm_df_pred.loc[
        :development_end - 1,
        "split"
    ] = "trainval"

    # Ensemble mean
    lstm_df_pred.loc[
        development_end:,
        "LSTM_Pred_PP_mean"
    ] = avg_test_pred
    
    # Individual model predictions
    for run_number in range(N_RUNS):
        lstm_df_pred.loc[
            development_end:,
            f"LSTM_Pred_PP_{run_number + 1}"
        ] = test_preds[run_number]

    lstm_df_pred.loc[
        development_end:,
        "split"
    ] = "test"

    os.makedirs(
        "preds",
        exist_ok=True
    )

    prediction_path = (
        f"preds/lstm3_{name}_pred.csv"
    )

    lstm_df_pred.to_csv(
        prediction_path,
        index=False
    )

    print(
        f"\nPredictions saved to: "
        f"{prediction_path}"
    )
    
    
    

## Now run LSTM 4

for name, my_df in datasets.items():

    print(f"\n{'='*60}")
    print(f"LSTM on dataset {name}")
    print(f"{'='*60}")

    my_df = my_df.copy()

    # Model save paths
    model_dir = os.path.join("lstm_models", name)
    os.makedirs(model_dir, exist_ok=True)

    model_paths = [
        os.path.join(
            model_dir,
            f"lstm4_{name}_run_{i:02d}.keras"
        )
        for i in range(1, N_RUNS + 1)
    ]

    metadata_path = os.path.join(
        model_dir,
        f"lstm4_{name}_metadata.json"
    )

    # ------------------------------------------------------------
    # HOLD OUT FINAL 15% AS TEST
    # ------------------------------------------------------------
    
    my_df = my_df.copy()

    X = my_df.drop(columns=['asinh_ipp','Imon','rowid', 'Idstd'])
    y = my_df['asinh_ipp']

    # Hold out ONLY the final 15% as test
    test_size = int(0.15 * len(my_df))
    development_end = len(my_df) - test_size

    development_df = my_df.iloc[:development_end].copy()
    test_df = my_df.iloc[development_end:].copy()

    # Predictor columns
    feature_cols = [
        c for c in my_df.columns
        if c not in [
            'asinh_ipp','Imon','rowid', 'Idstd'
        ]
    ]

    all_cols = feature_cols + ['asinh_ipp']

    print(f"\nDevelopment: {len(development_df)}")
    print(f"Test: {len(test_df)}")

    # ------------------------------------------------------------
    # SCALE USING DEVELOPMENT PERIOD ONLY
    # ------------------------------------------------------------

    scaler = MinMaxScaler()

    development_raw = development_df[all_cols].values

    development_scaled = scaler.fit_transform(
        development_raw
    )

    # Create development sequences
    X_dev, y_dev = create_sequences(
        development_scaled,
        SEQ_LEN
    )

    print(f"\nDevelopment sequences: {len(X_dev)}")
    print(f"Sequence length: {SEQ_LEN}")

    # Convert scaled target back to original units
    def inverse_target(y_scaled):
        dummy = np.zeros(
            (len(y_scaled), len(all_cols))
        )

        dummy[:, -1] = np.asarray(
            y_scaled
        ).flatten()

        return scaler.inverse_transform(
            dummy
        )[:, -1]

    # ------------------------------------------------------------
    # CREATE TEST SEQUENCES
    # ------------------------------------------------------------

    # Use the final SEQ_LEN development observations as
    # historical context for the first test prediction
    test_context = pd.concat([
        development_df.iloc[-SEQ_LEN:][all_cols],
        test_df[all_cols]
    ])

    test_context_scaled = scaler.transform(
        test_context.values
    )

    X_test, y_test_scaled = create_sequences(
        test_context_scaled,
        SEQ_LEN
    )

    assert len(X_test) == len(test_df)

    y_test = inverse_target(y_test_scaled)
    y_dev_original = inverse_target(y_dev)

    # ------------------------------------------------------------
    # MODEL PARAMETERS
    # ------------------------------------------------------------

    params = {
        "units": 128,
        "dense_units": 32,
        "dropout_rate": 0.15
    }

    batch_size = 8

    # ------------------------------------------------------------
    # ROLLING CV
    print("\n" + "=" * 60)
    print("ROLLING CROSS-VALIDATION")
    print("=" * 60)

    rolling_cv = RollingTimeCV(
        n_splits=5,
        val_size_ratio=0.176
    )

    best_epochs = []

    for fold, (train_idx, val_idx) in enumerate(
        rolling_cv.split(X_dev, y_dev),
        start=1
    ):

        print(
            f"\nCV fold {fold}: "
            f"train={len(train_idx)}, "
            f"val={len(val_idx)}"
        )

        # Chronological early-stopping split within the
        # CV training data
        early_stop_size = int(
            0.15 * len(train_idx)
        )

        fit_idx = train_idx[:-early_stop_size]
        early_idx = train_idx[-early_stop_size:]

        # Clear previous model
        tf.keras.backend.clear_session()
        # Give each CV fold a reproducible seed
        tf.keras.utils.set_random_seed(
            SEED + fold
        )

        # Build ONE model for this fold
        lstm_cv = build_lstm_4(
            units=params["units"],
            dense_units=params["dense_units"],
            dropout_rate=params["dropout_rate"],
            n_features=X_dev.shape[2]
        )

        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        )

        # Train the single CV model
        history = lstm_cv.fit(
            X_dev[fit_idx],
            y_dev[fit_idx],
            validation_data=(
                X_dev[early_idx],
                y_dev[early_idx]
            ),
            epochs=100,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=0
        )

        # Determine the epoch with the lowest
        # early-stopping validation loss
        best_epoch = int(
            np.argmin(
                history.history["val_loss"]
            ) + 1
        )

        best_epochs.append(best_epoch)

        print(
            f"Best epoch for fold {fold}: "
            f"{best_epoch}"
        )

        # Delete CV model before moving to next fold
        del lstm_cv
        tf.keras.backend.clear_session()

    # ------------------------------------------------------------
    # SELECT FINAL NUMBER OF EPOCHS
    # ------------------------------------------------------------

    median_epochs = int(
        np.median(best_epochs)
    )

    print("\n" + "-" * 60)
    print("CV EPOCH SELECTION")
    print("-" * 60)

    print(f"Best epochs by fold: {best_epochs}")
    print(f"Median best epoch: {median_epochs}")
    metadata = {
        "dataset": name,
        "seq_len": SEQ_LEN,
        "n_runs": N_RUNS,
        "units": params["units"],
        "dense_units": params["dense_units"],
        "dropout_rate": params["dropout_rate"],
        "batch_size": batch_size,
        "median_epochs": median_epochs,
        "best_epochs_by_fold": best_epochs
    }

    with open(metadata_path, "w") as f:
        json.dump(
            metadata,
            f,
            indent=4
        )

    print(
        f"\nTraining metadata saved to: "
        f"{metadata_path}"
    )

    # ------------------------------------------------------------
    # TRAIN 10 FINAL MODELS
    #
    # Each model:
    # - uses the same parameters
    # - uses the same development period
    # - uses the same number of epochs
    # - has a different random seed
    #
    # These are the ONLY models used for the final
    # train/validation and test metrics.
    # ------------------------------------------------------------

    print("\n" + "=" * 60)
    print("TRAINING 10 FINAL LSTM MODELS")
    print("=" * 60)

    train_preds = []
    test_preds = []


    for i in range(N_RUNS):

        run_number = i + 1

        print(
            f"\nTraining final LSTM "
            f"run {run_number}/{N_RUNS}"
        )

        # Clear previous model
        tf.keras.backend.clear_session()

        # Different seed for each ensemble member
        # Starting at SEED + 1 so the final models
        # do not use the original CV seed
        run_seed = SEED + run_number

        tf.keras.utils.set_random_seed(
            run_seed
        )

        # Build final model
        lstm_final = build_lstm_4(
            units=params["units"],
            dense_units=params["dense_units"],
            dropout_rate=params["dropout_rate"],
            n_features=X_dev.shape[2]
        )

        # Train on the ENTIRE development period
        # using the median number of epochs selected
        # through rolling CV
        lstm_final.fit(
            X_dev,
            y_dev,
            epochs=median_epochs,
            batch_size=batch_size,
            verbose=0
        )

        # --------------------------------------------------------
        # PREDICTIONS
        # --------------------------------------------------------

        y_dev_pred_scaled = (
            lstm_final
            .predict(
                X_dev,
                verbose=0
            )
            .flatten()
        )

        y_test_pred_scaled = (
            lstm_final
            .predict(
                X_test,
                verbose=0
            )
            .flatten()
        )

        # Convert back to original units
        y_dev_pred = inverse_target(
            y_dev_pred_scaled
        )

        y_test_pred = inverse_target(
            y_test_pred_scaled
        )

        # Save predictions for ensemble averaging
        train_preds.append(y_dev_pred)
        test_preds.append(y_test_pred)


        # --------------------------------------------------------
        # SAVE MODEL
        # --------------------------------------------------------

        model_path = model_paths[i]

        lstm_final.save(
            model_path
        )

        print(
            f"Model saved to: "
            f"{model_path}"
        )

        del lstm_final
        tf.keras.backend.clear_session()

    print(
        "\nAll 10 LSTM models have been saved."
    )

    # ------------------------------------------------------------
    # AVERAGE PREDICTIONS ACROSS THE 10 MODELS
    # ------------------------------------------------------------

    avg_train_pred = np.mean(train_preds, axis=0)

    avg_test_pred = np.mean(test_preds, axis=0)

    # ------------------------------------------------------------
    # SAVE PREDICTIONS
    # ------------------------------------------------------------

    lstm_df_pred = my_df[
        [
            'rowid'
        ]
    ].copy()

    lstm_df_pred = lstm_df_pred.reset_index(drop=True)

    # Ensemble mean
    lstm_df_pred["LSTM_Pred_PP_mean"] = np.nan
    
    # Individual model predictions
    for run_number in range(1, N_RUNS + 1):
        lstm_df_pred[f"LSTM_Pred_PP_{run_number}"] = np.nan

    lstm_df_pred.loc
    lstm_df_pred["split"] = ""

    development_prediction_start = SEQ_LEN
    development_prediction_end = development_end

    # Development predictions start after the first SEQ_LEN
    # observations because those observations are used as
    # sequence context
    # Ensemble mean
    lstm_df_pred.loc[
        development_prediction_start:
        development_prediction_end - 1,
        "LSTM_Pred_PP_mean"
    ] = avg_train_pred
    
    # Individual model predictions
    for run_number in range(N_RUNS):
        lstm_df_pred.loc[
            development_prediction_start:
            development_prediction_end - 1,
            f"LSTM_Pred_PP_{run_number + 1}"
        ] = train_preds[run_number]


    lstm_df_pred.loc[
        :development_end - 1,
        "split"
    ] = "trainval"

    # Ensemble mean
    lstm_df_pred.loc[
        development_end:,
        "LSTM_Pred_PP_mean"
    ] = avg_test_pred
    
    # Individual model predictions
    for run_number in range(N_RUNS):
        lstm_df_pred.loc[
            development_end:,
            f"LSTM_Pred_PP_{run_number + 1}"
        ] = test_preds[run_number]

    lstm_df_pred.loc[
        development_end:,
        "split"
    ] = "test"

    os.makedirs(
        "preds",
        exist_ok=True
    )

    prediction_path = (
        f"preds/lstm4_{name}_pred.csv"
    )

    lstm_df_pred.to_csv(
        prediction_path,
        index=False
    )

    print(
        f"\nPredictions saved to: "
        f"{prediction_path}"
    )
    
    
    
    

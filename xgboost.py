#!/usr/bin/env python
# coding: utf-8

import numpy as np
import pandas as pd
import math
from pathlib import Path
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, BaseCrossValidator
from sklearn.model_selection import RandomizedSearchCV
import random
import joblib
import os
import time

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

os.chdir(r"/Users/mpk9bp/Documents/BATS_v2")

# create directories if they dont exist
Path("preds").mkdir(parents=True, exist_ok=True)
Path("models").mkdir(parents=True, exist_ok=True)
Path("tables").mkdir(parents=True, exist_ok=True)

df = pd.read_csv('df_sets/bats_env_data.csv')

df.columns = ["Itime", "Imon", "Id", "Idstd", "ipp", "imld", "ipar", "ichl", "It", "ino3", "ipo4", "ipoc"]

df['ipp'].describe() 

df["rowid"] = range(1, len(df) + 1)
df["asinh_ipp"] = np.arcsinh(df["ipp"])

df= df.drop(columns="ipp")

datasets = {
    "A": df, # with chl and poc
    # "B": df_b, 
    # "C": df_c,
    # "D": df_d
}

df.columns

# XGB

# Rolling time-series CV
class RollingTimeCV(BaseCrossValidator):
    def __init__(self, n_splits=5, val_size_ratio=0.176):
        self.n_splits = n_splits
        self.val_size_ratio = val_size_ratio

    def split(self, X, y=None, groups=None):
        n = len(X)
        val_size = int(self.val_size_ratio * n)
        split_points = np.linspace(int(n * 0.4), n - val_size, self.n_splits, dtype=int)
        for train_end in split_points:
            train_idx = np.arange(0, train_end)
            val_idx = np.arange(train_end, train_end + val_size)
            yield train_idx, val_idx

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

for name, my_df in datasets.items():
    print(f"\n{'='*60}\nXGB on dataset {name}\n{'='*60}")

    my_df = my_df.copy()

    X = my_df.drop(columns=['asinh_ipp','Itime','Imon','rowid', 'Idstd'])
    y = my_df['asinh_ipp']

    # Hold out ONLY the final 15% as test
    test_size = int(0.15 * len(my_df))
    development_end = len(my_df) - test_size

    X_dev = X.iloc[:development_end]
    y_dev = y.iloc[:development_end]
    X_test = X.iloc[development_end:]
    y_test = y.iloc[development_end:]

    print(f"\nDevelopment: {len(X_dev)}")
    print(f"Test: {len(X_test)}")


    # Hyperparameter tuning using rolling CV
    xgb_base = XGBRegressor(random_state=SEED, objective='reg:squarederror')
    param_grid = {
        'learning_rate': [0.003, 0.01, 0.03, 0.1],
        'n_estimators': [1000],
        'max_depth': [3, 5, 7],
        'min_child_weight': [1, 5, 20, 40],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 0.9, 1.0],
        'reg_alpha': [0, 1e-3, 1e-2],
        'reg_lambda': [0.1, 1, 10],
        'gamma': [0.01]
    }

    
    # # You can do another grid search to zoom in on results from the first search.  Eg:
    # param_grid = {
    #     'learning_rate': [.0005, .001, 0.002, 0.003, 0.004, .005],
    #     'n_estimators': [1000],
    #     'max_depth': [5],
    #     'min_child_weight': [10, 20, 30, 40, 60],
    #     'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
    #     'colsample_bytree': [0.75, 0.8, 0.85, 0.9, 0.95, 1.0],
    #     'reg_alpha': [1e-3, 1e-2],
    #     'reg_lambda': [1],
    #     'gamma': [0.01]
    # }

    rolling_cv = RollingTimeCV(n_splits=5)
    grid = RandomizedSearchCV(estimator=xgb_base,  # Using a random search instead of a grid search to save time 
                              param_distributions=param_grid, 
                              n_iter=100,   
                              scoring='r2', 
                              cv=rolling_cv, 
                              verbose=1)

    print("\nStarting XGB random search...")
    grid_start = time.perf_counter()
    
    grid.fit(X_dev, y_dev)
    
    grid_time = time.perf_counter() - grid_start
    
    print(
        f"\nGrid search completed in "
        f"{grid_time:.1f} seconds "
        f"({grid_time/60:.2f} minutes)"
    )

    cols = [
        "mean_test_score",
        "std_test_score",
        "rank_test_score",
        "param_learning_rate",
        "param_n_estimators",
        "param_max_depth",
        "param_min_child_weight",
        "param_subsample",
        "param_colsample_bytree",
        "param_reg_alpha",
        "param_reg_lambda",
        "param_gamma",
    ]

    grid_results = pd.DataFrame(grid.cv_results_)

    grid_results_sorted = (
        grid_results
        .sort_values("mean_test_score", ascending=False)
    )

    print("\nTop 10 XGB parameter sets:")
    print(
        grid_results_sorted[cols]
        .head(10)
        .to_string(index=False)
    )

    
    # Save tuning table
    results = pd.DataFrame(grid.cv_results_)
    results.to_csv(
        f"tables/xgb_name}_gridsearch_results.csv",
        index=False
    )

    params = grid.best_params_
    print("\nBest XGB parameters:", params)
    print(f"Best rolling CV R²: {grid.best_score_:.3f}")

    # Generate out-of-fold validation predictions
    oof_predictions = np.full(len(X_dev), np.nan)
    oof_fold = np.full(len(X_dev), np.nan)

    for fold, (train_idx, val_idx) in enumerate(rolling_cv.split(X_dev, y_dev), start=1):
        print(f"CV fold {fold}: train={len(train_idx)}, val={len(val_idx)}")

        xgb_cv = XGBRegressor(**params, objective='reg:squarederror', random_state=SEED)
        xgb_cv.fit(X_dev.iloc[train_idx], y_dev.iloc[train_idx], verbose=False)

        val_pred = xgb_cv.predict(X_dev.iloc[val_idx])
        # val_pred = np.maximum(val_pred, 0)

        oof_predictions[val_idx] = val_pred
        oof_fold[val_idx] = fold

    # Evaluate out-of-fold predictions
    valid_oof = ~np.isnan(oof_predictions)
    y_oof = y_dev.iloc[np.where(valid_oof)[0]]
    pred_oof = oof_predictions[valid_oof]

    # Train final XGB models on ALL development data
    n_runs = 10
    train_preds = []
    test_preds = []

    for i in range(n_runs):
        print(f"\nTraining final XGB run {i + 1}/{n_runs}")

        xgb_final = XGBRegressor(**params, objective='reg:squarederror', random_state=i)
        xgb_final.fit(X_dev, y_dev, verbose=False)

        y_dev_pred = xgb_final.predict(X_dev)
        y_test_pred = xgb_final.predict(X_test)

        train_preds.append(y_dev_pred)
        test_preds.append(y_test_pred)

    # Average predictions across 10 XGBs
    avg_train_pred = np.mean(train_preds, axis=0)
    avg_test_pred = np.mean(test_preds, axis=0)

    # Save predictions
    xgb_df_pred = my_df[['rowid']].copy()
    xgb_df_pred["XGB_Pred_asinh_ipp"] = np.nan
    xgb_df_pred["split"] = ""

    # Rolling CV validation predictions
    xgb_df_pred.loc[:development_end - 1, "XGB_Pred_asinh_ipp"] = avg_train_pred
    xgb_df_pred.loc[:development_end - 1, "split"] = "trainval"

    # Final test predictions
    xgb_df_pred.loc[development_end:, "XGB_Pred_asinh_ipp"] = avg_test_pred
    xgb_df_pred.loc[development_end:, "split"] = "test"

    prediction_path = f"preds/xgb_{name}_pred.csv"
    xgb_df_pred.to_csv(prediction_path, index=False)
    print(f"\nPredictions saved to: {prediction_path}")

    # Save final model trained on all development data
    final_xgb = XGBRegressor(**params, objective='reg:squarederror', random_state=SEED)
    final_xgb.fit(X_dev, y_dev, verbose=False)

    model_path = f"models/xgb_{name}_model.joblib"
    joblib.dump(final_xgb, model_path)
    print(f"Model saved to: {model_path}")

    # Save feature importance
    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": final_xgb.feature_importances_
    }).sort_values("Importance", ascending=False)

    importance_df.to_csv(f"tables/xgb_{name}_feature_importance.csv", index=False)

print(my_df.columns.tolist())


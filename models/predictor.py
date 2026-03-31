from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor


class ReturnPredictor:
    def __init__(self, model_name: str = "xgboost") -> None:
        self.model_name = model_name
        if model_name == "random_forest":
            self.model = RandomForestRegressor(
                n_estimators=300,
                max_depth=6,
                random_state=42,
                n_jobs=-1,
            )
        else:
            self.model = XGBRegressor(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="reg:squarederror",
                random_state=42,
            )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.model.fit(X, y)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        preds = self.predict(X)
        return {
            "rmse": float(np.sqrt(mean_squared_error(y, preds))),
            "r2": float(r2_score(y, preds)),
        }


def time_split_train_test(df: pd.DataFrame, feature_cols: list[str], split_ratio: float = 0.8):
    split_index = int(len(df) * split_ratio)
    train = df.iloc[:split_index].copy()
    test = df.iloc[split_index:].copy()
    X_train = train[feature_cols]
    y_train = train["target_forward_return"]
    X_test = test[feature_cols]
    y_test = test["target_forward_return"]
    return X_train, X_test, y_train, y_test, train, test

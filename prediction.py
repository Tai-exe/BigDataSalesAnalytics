import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. CAC HAM HO TRO
# ============================================================

def _calculate_metrics(y_true, y_pred):
    """Tinh cac chi so danh gia mo hinh."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mse = mean_squared_error(y_true, y_pred)

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred))
        if len(y_true) >= 2 else float("nan"),
    }


def _create_features(data):
    """Tao dac trung thoi gian va mua vu."""
    dates = pd.to_datetime(data["month"])
    month_number = dates.dt.month

    return pd.DataFrame(
        {
            "time_index": data["time_index"].to_numpy(dtype=float),
            "month_sin": np.sin(2 * np.pi * month_number / 12),
            "month_cos": np.cos(2 * np.pi * month_number / 12),
        },
        index=data.index,
    )


def _seasonal_predictions(train_data, target_data):
    """Du bao bang doanh thu trung binh cua cung thang trong tap train."""
    seasonal_average = (
        train_data.assign(
            calendar_month=pd.to_datetime(train_data["month"]).dt.month
        )
        .groupby("calendar_month")["actual_revenue"]
        .mean()
    )

    target_months = pd.to_datetime(target_data["month"]).dt.month
    predictions = target_months.map(seasonal_average)

    # Thang chua xuat hien trong tap train se dung doanh thu trung binh.
    predictions = predictions.fillna(train_data["actual_revenue"].mean())

    return predictions.to_numpy(dtype=float)


# ============================================================
# 2. HAM DU DOAN DOANH THU
# ============================================================

def predict_revenue(data, forecast_months=3):
    """
    Du doan doanh thu theo thang.

    So sanh 3 phuong phap:
    - Linear Regression
    - Average Baseline
    - Seasonal Baseline

    Chon phuong phap co MAE thap nhat tren tap test theo thu tu thoi gian.
    """

    # --------------------------------------------------------
    # 2.1 KIEM TRA DAU VAO
    # --------------------------------------------------------
    if (
        isinstance(forecast_months, bool)
        or not isinstance(forecast_months, (int, np.integer))
        or forecast_months < 1
    ):
        raise ValueError("So thang du doan phai la so nguyen duong.")

    df = pd.DataFrame(data).copy()

    required_columns = ["order_date", "total_amount"]
    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Thieu cot du lieu: " + ", ".join(missing_columns)
        )

    if df.empty:
        raise ValueError("Du lieu dau vao dang rong.")

    # --------------------------------------------------------
    # 2.2 LAM SACH DU LIEU
    # --------------------------------------------------------
    original_count = len(df)

    df["order_date"] = pd.to_datetime(
        df["order_date"], errors="coerce"
    )
    df["total_amount"] = pd.to_numeric(
        df["total_amount"], errors="coerce"
    )

    df = df.dropna(subset=required_columns)
    df = df[np.isfinite(df["total_amount"])]
    df = df[df["total_amount"] >= 0]

    if df.empty:
        raise ValueError("Khong co du lieu hop le de du doan.")

    cleaned_count = len(df)

    # --------------------------------------------------------
    # 2.3 TONG HOP DOANH THU THEO THANG
    # --------------------------------------------------------
    monthly = (
        df.groupby(df["order_date"].dt.to_period("M"))["total_amount"]
        .sum()
        .sort_index()
    )

    full_range = pd.period_range(
        start=monthly.index.min(),
        end=monthly.index.max(),
        freq="M",
    )
    monthly = monthly.reindex(full_range, fill_value=0.0)

    result = pd.DataFrame(
        {
            "month": monthly.index.to_timestamp(),
            "actual_revenue": monthly.to_numpy(dtype=float),
        }
    )
    result["time_index"] = np.arange(len(result), dtype=int)

    total_months = len(result)

    if total_months < 12:
        raise ValueError(
            f"Chi co {total_months} thang du lieu. "
            "Can it nhat 12 thang de huan luyen va danh gia mo hinh."
        )

    # --------------------------------------------------------
    # 2.4 CHIA TRAIN / TEST THEO THOI GIAN
    # --------------------------------------------------------
    test_size = max(3, int(np.ceil(total_months * 0.2)))
    test_size = min(test_size, total_months - 6)
    split_index = total_months - test_size

    train_data = result.iloc[:split_index].copy()
    test_data = result.iloc[split_index:].copy()

    X_train = _create_features(train_data)
    X_test = _create_features(test_data)
    y_train = train_data["actual_revenue"]
    y_test = test_data["actual_revenue"]

    # --------------------------------------------------------
    # 2.5 MO HINH LINEAR REGRESSION
    # --------------------------------------------------------
    test_model = LinearRegression()
    test_model.fit(X_train, y_train)

    linear_predictions = np.maximum(test_model.predict(X_test), 0)
    linear_metrics = _calculate_metrics(y_test, linear_predictions)

    # --------------------------------------------------------
    # 2.6 BASELINE TRUNG BINH
    # --------------------------------------------------------
    average_value = float(y_train.mean())
    average_predictions = np.full(len(y_test), average_value, dtype=float)
    average_metrics = _calculate_metrics(y_test, average_predictions)

    # --------------------------------------------------------
    # 2.7 BASELINE MUA VU
    # --------------------------------------------------------
    seasonal_predictions = _seasonal_predictions(train_data, test_data)
    seasonal_predictions = np.maximum(seasonal_predictions, 0)
    seasonal_metrics = _calculate_metrics(y_test, seasonal_predictions)

    # --------------------------------------------------------
    # 2.8 SO SANH CAC PHUONG PHAP
    # --------------------------------------------------------
    comparison = pd.DataFrame(
        [
            {"Model": "Linear Regression", **linear_metrics},
            {"Model": "Average Baseline", **average_metrics},
            {"Model": "Seasonal Baseline", **seasonal_metrics},
        ]
    ).sort_values("MAE", ascending=True).reset_index(drop=True)

    selected_model_name = str(comparison.iloc[0]["Model"])

    prediction_map = {
        "Linear Regression": linear_predictions,
        "Average Baseline": average_predictions,
        "Seasonal Baseline": seasonal_predictions,
    }
    selected_test_predictions = prediction_map[selected_model_name]

    metrics_map = {
        "Linear Regression": linear_metrics,
        "Average Baseline": average_metrics,
        "Seasonal Baseline": seasonal_metrics,
    }
    selected_metrics = metrics_map[selected_model_name]

    # --------------------------------------------------------
    # 2.9 HUAN LUYEN LINEAR REGRESSION TREN TOAN BO DU LIEU
    # --------------------------------------------------------
    X_all = _create_features(result)
    y_all = result["actual_revenue"]

    final_model = LinearRegression()
    final_model.fit(X_all, y_all)

    # --------------------------------------------------------
    # 2.10 DU BAO CAC THANG TUONG LAI
    # --------------------------------------------------------
    future_dates = pd.date_range(
        start=result["month"].iloc[-1] + pd.offsets.MonthBegin(1),
        periods=int(forecast_months),
        freq="MS",
    )

    future_data = pd.DataFrame(
        {
            "month": future_dates,
            "time_index": np.arange(
                total_months,
                total_months + int(forecast_months),
                dtype=int,
            ),
        }
    )
    X_future = _create_features(future_data)

    if selected_model_name == "Linear Regression":
        future_predictions = final_model.predict(X_future)
    elif selected_model_name == "Seasonal Baseline":
        future_predictions = _seasonal_predictions(result, future_data)
    else:
        future_predictions = np.full(
            int(forecast_months), float(y_all.mean()), dtype=float
        )

    future_predictions = np.maximum(
        np.asarray(future_predictions, dtype=float), 0
    )

    forecast = pd.DataFrame(
        {
            "month": future_dates,
            "predicted_revenue": future_predictions,
        }
    )

    # --------------------------------------------------------
    # 2.11 KET QUA KIEM TRA TREN TAP TEST
    # --------------------------------------------------------
    test_results = pd.DataFrame(
        {
            "month": test_data["month"].to_numpy(),
            "actual_revenue": y_test.to_numpy(dtype=float),
            "predicted_revenue": selected_test_predictions,
        }
    )

    # --------------------------------------------------------
    # 2.12 TRA KET QUA CHO APP.PY
    # --------------------------------------------------------
    return {
        "monthly_data": result,
        "forecast": forecast,
        "metrics": selected_metrics,
        "model": final_model,
        "model_name": selected_model_name,
        "model_comparison": comparison,
        "linear_regression_metrics": linear_metrics,
        "baseline_metrics": average_metrics,
        "seasonal_metrics": seasonal_metrics,
        "test_results": test_results,
        "data_quality": {
            "original_rows": int(original_count),
            "valid_rows": int(cleaned_count),
            "removed_rows": int(original_count - cleaned_count),
            "total_months": int(total_months),
            "train_months": int(len(train_data)),
            "test_months": int(len(test_data)),
        },
    }

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
MART_PATH = ROOT / "data" / "gold" / "mart_pm10_weather.parquet"
OUTPUT_DIR = ROOT / "data" / "forecast"
CONFIG_PATH = ROOT / "forecast.json"


def load_config():
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"не найден файл настроек {CONFIG_PATH}")
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)
    station_id = str(config["station_id"]).strip()
    horizon_hours = int(config["horizon_hours"])
    train_share = float(config["train_share"])
    model_settings = config["random_forest"]
    if not station_id or horizon_hours < 1 or not 0.5 <= train_share < 0.9:
        raise ValueError("проверьте station_id, horizon_hours и train_share в forecast.json")
    return station_id, horizon_hours, train_share, model_settings


def load_mart(target_station):
    if not MART_PATH.is_file():
        raise FileNotFoundError(
            f"не найдена витрина {MART_PATH}; сначала выполните python process.py"
        )
    frame = pd.read_parquet(MART_PATH)
    required = {
        "station_id", "timestamp", "pm10_ug_m3", "temperature_c",
        "relative_humidity_pct", "precipitation_mm", "pressure_hpa",
        "wind_speed_ms", "wind_direction_deg"
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("в витрине отсутствуют поля: " + ", ".join(missing))

    frame = frame.loc[frame["station_id"] == target_station].copy()
    if frame.empty:
        raise ValueError(f"в Gold-витрине нет станции {target_station}")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame = frame.sort_values("timestamp")
    if frame["timestamp"].duplicated().any():
        raise ValueError("в Gold-витрине есть повторные временные метки целевой станции")
    return frame


def build_features(frame, horizon_hours):
    start = frame["timestamp"].min().floor("h")
    end = frame["timestamp"].max().floor("h")
    full_index = pd.date_range(start=start, end=end, freq="h")
    hourly = frame.set_index("timestamp").reindex(full_index)
    y = hourly["pm10_ug_m3"].astype(float)

    features = pd.DataFrame(index=full_index)
    features["pm10_now"] = y
    features["pm10_lag_24h"] = y.shift(24)
    features["pm10_lag_48h"] = y.shift(48)
    features["pm10_mean_previous_24h"] = y.rolling(24, min_periods=24).mean()
    features["pm10_std_previous_24h"] = y.rolling(24, min_periods=24).std()

    weather_columns = {
        "temperature_c": "temperature_now",
        "relative_humidity_pct": "humidity_now",
        "precipitation_mm": "precipitation_now",
        "pressure_hpa": "pressure_now",
        "wind_speed_ms": "wind_speed_now",
        "wind_direction_deg": "wind_direction_now",
    }
    for source, target in weather_columns.items():
        features[target] = hourly[source].astype(float)

    forecast_time = full_index + pd.Timedelta(hours=horizon_hours)
    features["target_hour"] = forecast_time.hour
    features["target_weekday"] = forecast_time.day_of_week
    features["target_time"] = forecast_time
    features["actual_pm10"] = y.shift(-horizon_hours)

    feature_columns = [column for column in features.columns if column not in {"target_time", "actual_pm10"}]
    dataset = features.dropna(subset=feature_columns + ["actual_pm10"]).copy()
    dataset = dataset.replace([np.inf, -np.inf], np.nan).dropna()
    return dataset, feature_columns, full_index


def calculate_metrics(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def main():
    target_station, horizon_hours, train_share, model_settings = load_config()
    frame = load_mart(target_station)
    dataset, feature_columns, full_index = build_features(frame, horizon_hours)
    if len(dataset) < 100:
        raise ValueError(
            f"после подготовки осталось только {len(dataset)} строк; для временной проверки недостаточно наблюдений"
        )

    split_position = int(len(full_index) * train_share)
    split_time = full_index[split_position]
    train = dataset.loc[dataset["target_time"] <= split_time]
    test = dataset.loc[dataset.index >= split_time]

    if len(train) < 50 or len(test) < 30:
        raise ValueError(
            f"недостаточно данных после временного разделения: обучение={len(train)}, тест={len(test)}"
        )

    x_train = train[feature_columns]
    y_train = train["actual_pm10"]
    x_test = test[feature_columns]
    y_test = test["actual_pm10"]

    baseline_prediction = test["pm10_now"].to_numpy()

    model = RandomForestRegressor(**model_settings)
    model.fit(x_train, y_train)
    model_prediction = model.predict(x_test)

    baseline_metrics = calculate_metrics(y_test, baseline_prediction)
    model_metrics = calculate_metrics(y_test, model_prediction)
    improvement = None
    if baseline_metrics["mae"] > 0:
        improvement = (baseline_metrics["mae"] - model_metrics["mae"]) / baseline_metrics["mae"] * 100

    predictions = pd.DataFrame({
        "forecast_issued_at": test.index,
        "target_time": test["target_time"].to_numpy(),
        "actual_pm10_ug_m3": y_test.to_numpy(),
        "baseline_prediction_ug_m3": baseline_prediction,
        "random_forest_prediction_ug_m3": model_prediction,
    })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(OUTPUT_DIR / "predictions.parquet", index=False)
    metrics = {
        "station_id": target_station,
        "horizon_hours": horizon_hours,
        "validation": "chronological holdout; train labels end at split time; each test forecast targets the value 24 hours later",
        "train_share": train_share,
        "split_time": split_time.isoformat(),
        "total_source_rows": int(len(frame)),
        "usable_supervised_rows": int(len(dataset)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_target_start": train["target_time"].min().isoformat(),
        "train_target_end": train["target_time"].max().isoformat(),
        "test_issue_start": test.index.min().isoformat(),
        "test_target_start": test["target_time"].min().isoformat(),
        "test_target_end": test["target_time"].max().isoformat(),
        "baseline": baseline_metrics,
        "random_forest": model_metrics,
        "random_forest_mae_improvement_percent": None if improvement is None else float(improvement),
        "features": feature_columns,
        "future_weather_used": False,
    }
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("Прогнозирование завершено.")
    print(f"Станция: {target_station}")
    print(f"Горизонт прогноза: {horizon_hours} часа")
    print(f"Исходных измерений: {len(frame)}")
    print(f"Строк после подготовки признаков: {len(dataset)}")
    print(f"Временная граница проверки: {split_time}")
    print(f"Обучающая выборка: {len(train)}")
    print(f"Период целевых значений обучения: {train['target_time'].min()} — {train['target_time'].max()}")
    print(f"Тестовая выборка: {len(test)}")
    print(f"Период тестовых целевых значений: {test['target_time'].min()} — {test['target_time'].max()}")
    print("Базовая модель — сохранение последнего известного значения:")
    print(f"  MAE: {baseline_metrics['mae']:.3f} мкг/м³")
    print(f"  RMSE: {baseline_metrics['rmse']:.3f} мкг/м³")
    print(f"  R²: {baseline_metrics['r2']:.3f}")
    print("Дополнительная модель — Random Forest:")
    print(f"  MAE: {model_metrics['mae']:.3f} мкг/м³")
    print(f"  RMSE: {model_metrics['rmse']:.3f} мкг/м³")
    print(f"  R²: {model_metrics['r2']:.3f}")
    if improvement is not None:
        print(f"Изменение MAE относительно базовой модели: {improvement:+.2f} %")
    print(f"Результаты: {OUTPUT_DIR}")
    print("Будущие погодные значения в признаки не включались.")


if __name__ == "__main__":
    main()

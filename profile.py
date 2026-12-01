import hashlib
import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PROCESSING_CONFIG = ROOT / "processing.json"
INGEST_CONFIG = ROOT / "config.json"
PROFILE_DB = DATA_DIR / "meta" / "profile.sqlite"

PM10_COLUMNS = {
    "station_id", "sampling_point", "pollutant_code", "measurement_start",
    "measurement_end", "pm10_ug_m3", "validity_flag", "verification_flag", "unit"
}
WEATHER_COLUMNS = {
    "timestamp", "temperature_c", "relative_humidity_pct", "precipitation_mm",
    "pressure_hpa", "wind_speed_ms", "wind_direction_deg"
}
GOLD_COLUMNS = {
    "station_id", "timestamp", "pm10_ug_m3", "temperature_c",
    "relative_humidity_pct", "precipitation_mm", "pressure_hpa",
    "wind_speed_ms", "wind_direction_deg", "weather_matched"
}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def connect_database():
    PROFILE_DB.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(PROFILE_DB)
    connection.execute(
        """CREATE TABLE IF NOT EXISTS profile_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT NOT NULL,
            finished_at TEXT,
            status TEXT NOT NULL,
            checks_total INTEGER NOT NULL DEFAULT 0,
            checks_passed INTEGER NOT NULL DEFAULT 0,
            checks_failed INTEGER NOT NULL DEFAULT 0,
            error TEXT
        )"""
    )
    connection.execute(
        """CREATE TABLE IF NOT EXISTS quality_checks (
            check_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            category TEXT NOT NULL,
            check_name TEXT NOT NULL,
            status TEXT NOT NULL,
            expected_value TEXT,
            actual_value TEXT,
            details TEXT,
            checked_at TEXT NOT NULL
        )"""
    )
    connection.execute(
        """CREATE TABLE IF NOT EXISTS data_lineage (
            entity_name TEXT NOT NULL,
            step_number INTEGER NOT NULL,
            step_name TEXT NOT NULL,
            component TEXT NOT NULL,
            object_path TEXT NOT NULL,
            description TEXT NOT NULL,
            source_url TEXT,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (entity_name, step_number)
        )"""
    )
    connection.execute(
        """CREATE TABLE IF NOT EXISTS object_history (
            history_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            object_name TEXT NOT NULL,
            version INTEGER NOT NULL,
            change_status TEXT NOT NULL,
            checksum TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            source_path TEXT NOT NULL,
            snapshot_path TEXT NOT NULL,
            recorded_at TEXT NOT NULL
        )"""
    )
    connection.commit()
    return connection


def read_parquet(relative_path):
    path = ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"не найден обязательный файл: {relative_path}")
    return pd.read_parquet(path), path


def add_check(checks, category, name, passed, expected, actual, details=""):
    checks.append({
        "category": category,
        "check_name": name,
        "status": "PASS" if passed else "FAIL",
        "expected_value": str(expected),
        "actual_value": str(actual),
        "details": details,
    })


def load_processing_summary():
    path = DATA_DIR / "meta" / "processing.sqlite"
    if not path.is_file():
        raise FileNotFoundError("не найден журнал обработки data/meta/processing.sqlite")
    with sqlite3.connect(path) as connection:
        row = connection.execute(
            """SELECT eea_rows_raw, eea_rows_valid, eea_rows_rejected,
                      duplicate_rows, station_count, weather_rows,
                      target_station_rows, mart_rows, status
               FROM processing_runs ORDER BY run_id DESC LIMIT 1"""
        ).fetchone()
    if row is None:
        raise ValueError("в журнале обработки нет завершённых запусков")
    return {
        "eea_rows_raw": row[0],
        "eea_rows_valid": row[1],
        "eea_rows_rejected": row[2],
        "duplicate_rows": row[3],
        "station_count": row[4],
        "weather_rows": row[5],
        "target_station_rows": row[6],
        "mart_rows": row[7],
        "status": row[8],
    }


def build_checks(tables, target_station, processing_summary, ingest_config):
    checks = []
    bronze_eea = tables["bronze_eea"]
    silver_pm10 = tables["silver_pm10"]
    silver_rejects = tables["silver_rejects"]
    silver_weather = tables["silver_weather"]
    dim_station = tables["dim_station"]
    dim_time = tables["dim_time"]
    gold = tables["gold"]

    pm10_missing = sorted(PM10_COLUMNS - set(silver_pm10.columns))
    weather_missing = sorted(WEATHER_COLUMNS - set(silver_weather.columns))
    gold_missing = sorted(GOLD_COLUMNS - set(gold.columns))
    add_check(
        checks, "Структура", "Обязательные поля очищенных и итоговых таблиц",
        not pm10_missing and not weather_missing and not gold_missing,
        "все обязательные поля присутствуют",
        f"PM10: {pm10_missing or 'полный набор'}; погода: {weather_missing or 'полный набор'}; Gold: {gold_missing or 'полный набор'}",
    )
    if pm10_missing or weather_missing or gold_missing:
        return checks

    required_pm10 = [
        "station_id", "sampling_point", "pollutant_code", "measurement_start",
        "measurement_end", "pm10_ug_m3", "validity_flag", "verification_flag", "unit"
    ]
    null_pm10 = int(silver_pm10[required_pm10].isna().sum().sum())
    add_check(
        checks, "Полнота", "Заполнение обязательных полей PM10",
        null_pm10 == 0, 0, null_pm10,
        "проверяются идентификатор станции, время, концентрация и признаки качества",
    )

    type_ok = (
        pd.api.types.is_datetime64_any_dtype(silver_pm10["measurement_start"])
        and pd.api.types.is_datetime64_any_dtype(silver_pm10["measurement_end"])
        and pd.api.types.is_numeric_dtype(silver_pm10["pm10_ug_m3"])
        and pd.api.types.is_integer_dtype(silver_pm10["pollutant_code"])
    )
    add_check(
        checks, "Типы", "Типы полей очищенных измерений",
        type_ok, "datetime для времени, числовые типы для кодов и концентрации",
        f"start={silver_pm10['measurement_start'].dtype}; value={silver_pm10['pm10_ug_m3'].dtype}; pollutant={silver_pm10['pollutant_code'].dtype}",
    )

    duplicate_count = int(silver_pm10.duplicated(
        subset=["sampling_point", "measurement_start", "pollutant_code"]
    ).sum())
    add_check(
        checks, "Уникальность", "Уникальность измерений PM10",
        duplicate_count == 0, 0, duplicate_count,
        "ключ: станция, начало интервала и код загрязнителя",
    )

    valid_values = set(pd.to_numeric(silver_pm10["pollutant_code"], errors="coerce").dropna().astype(int).unique()) == {5}
    valid_units = set(silver_pm10["unit"].dropna().astype(str).unique()) == {"µg/m³"}
    valid_flags = set(pd.to_numeric(silver_pm10["validity_flag"], errors="coerce").dropna().astype(int).unique()).issubset({1, 3})
    verified = bool((pd.to_numeric(silver_pm10["verification_flag"], errors="coerce") == 1).all())
    allowed_ok = valid_values and valid_units and valid_flags and verified
    add_check(
        checks, "Допустимость", "Коды загрязнителя, единицы и признаки EEA",
        allowed_ok, "PM10=5; единица µg/m³; Validity 1 или 3; Verification 1",
        f"pollutant={sorted(set(silver_pm10['pollutant_code'].dropna().astype(int)))}; units={sorted(set(silver_pm10['unit'].dropna().astype(str)))}; validity={sorted(set(silver_pm10['validity_flag'].dropna().astype(int)))}; verification={sorted(set(silver_pm10['verification_flag'].dropna().astype(int)))}",
    )

    pm_values = pd.to_numeric(silver_pm10["pm10_ug_m3"], errors="coerce")
    ranges_ok = bool(np.isfinite(pm_values.to_numpy(dtype=float)).all()) and bool((pm_values >= 0).all()) and bool((silver_pm10["measurement_end"] > silver_pm10["measurement_start"]).all())
    add_check(
        checks, "Диапазоны", "Допустимый диапазон концентрации и времени",
        ranges_ok, "PM10 неотрицательная; конец интервала позже начала",
        f"PM10 min={pm_values.min():.3f}; max={pm_values.max():.3f}; некорректных интервалов={int((silver_pm10['measurement_end'] <= silver_pm10['measurement_start']).sum())}",
    )

    station_ids = set(dim_station["station_id"].dropna().astype(str))
    silver_station_ids = set(silver_pm10["station_id"].dropna().astype(str))
    orphan_stations = sorted(silver_station_ids - station_ids)
    add_check(
        checks, "Ссылочная целостность", "Связь измерений со справочником станций",
        not orphan_stations, "каждый station_id присутствует в dim_station",
        f"неразрешённых идентификаторов: {len(orphan_stations)}",
        ", ".join(orphan_stations[:10]),
    )

    reject_reason_missing = int(silver_rejects["reject_reason"].isna().sum()) if "reject_reason" in silver_rejects.columns else len(silver_rejects)
    add_check(
        checks, "Обработка отклонений", "Причина сохранена для каждой отклонённой строки",
        reject_reason_missing == 0, 0, reject_reason_missing,
    )

    weather_required = [
        "timestamp", "temperature_c", "relative_humidity_pct", "precipitation_mm",
        "pressure_hpa", "wind_speed_ms", "wind_direction_deg"
    ]
    weather_nulls = int(silver_weather[weather_required].isna().sum().sum())
    add_check(
        checks, "Полнота", "Полнота почасовых погодных данных",
        weather_nulls == 0, 0, weather_nulls,
    )
    weather_types_ok = (
        pd.api.types.is_datetime64_any_dtype(silver_weather["timestamp"])
        and all(pd.api.types.is_numeric_dtype(silver_weather[column]) for column in weather_required[1:])
    )
    add_check(
        checks, "Типы", "Типы погодных временных и числовых полей",
        weather_types_ok, "timestamp — datetime; погодные показатели — числовые",
        f"timestamp={silver_weather['timestamp'].dtype}; temperature={silver_weather['temperature_c'].dtype}; humidity={silver_weather['relative_humidity_pct'].dtype}",
    )

    weather_duplicate_count = int(silver_weather.duplicated(subset=["timestamp"]).sum())
    add_check(
        checks, "Уникальность", "Уникальность погодных временных меток",
        weather_duplicate_count == 0, 0, weather_duplicate_count,
    )

    humidity_ok = silver_weather["relative_humidity_pct"].between(0, 100).all()
    precipitation_ok = (silver_weather["precipitation_mm"] >= 0).all()
    pressure_ok = (silver_weather["pressure_hpa"] > 0).all()
    wind_speed_ok = (silver_weather["wind_speed_ms"] >= 0).all()
    wind_direction_ok = silver_weather["wind_direction_deg"].between(0, 360).all()
    weather_ranges_ok = bool(humidity_ok and precipitation_ok and pressure_ok and wind_speed_ok and wind_direction_ok)
    add_check(
        checks, "Диапазоны", "Допустимые диапазоны погодных показателей",
        weather_ranges_ok, "влажность 0–100%; осадки и скорость ветра неотрицательные; давление положительное; направление 0–360°",
        f"влажность={silver_weather['relative_humidity_pct'].min():.1f}–{silver_weather['relative_humidity_pct'].max():.1f}%; осадки min={silver_weather['precipitation_mm'].min():.1f}; ветер min={silver_weather['wind_speed_ms'].min():.1f}",
    )

    target_silver = silver_pm10.loc[silver_pm10["station_id"].astype(str) == target_station].copy()
    target_gold = gold.loc[gold["station_id"].astype(str) == target_station].copy()
    gold_duplicates = int(gold.duplicated(subset=["station_id", "timestamp"]).sum())
    gold_count_ok = len(target_gold) == len(target_silver)
    add_check(
        checks, "Модель витрины", "Число строк Gold соответствует измерениям целевой станции",
        gold_count_ok, len(target_silver), len(target_gold),
    )
    add_check(
        checks, "Уникальность", "Уникальность ключа Gold (станция и время)",
        gold_duplicates == 0, 0, gold_duplicates,
    )

    weather_matches = int(target_gold["weather_matched"].fillna(False).astype(bool).sum())
    unmatched = int(len(target_gold) - weather_matches)
    add_check(
        checks, "Связь источников", "Сопоставление PM10 с погодой по времени",
        unmatched == 0, len(target_gold), weather_matches,
        "сопоставление выполняется по началу часового интервала",
    )

    dimension_times = set(pd.to_datetime(dim_time["timestamp"]).tolist())
    gold_times = set(pd.to_datetime(target_gold["timestamp"]).tolist())
    missing_times = len(gold_times - dimension_times)
    add_check(
        checks, "Ссылочная целостность", "Связь Gold со справочником времени",
        missing_times == 0, 0, missing_times,
    )

    bronze_provenance_fields = {"_source_system", "_source_file", "_source_sha256"}
    missing_provenance = sorted(bronze_provenance_fields - set(bronze_eea.columns))
    if not missing_provenance:
        provenance_nulls = int(bronze_eea[list(bronze_provenance_fields)].isna().sum().sum())
    else:
        provenance_nulls = len(bronze_eea) + 1
    add_check(
        checks, "Происхождение", "Наличие полей происхождения в Bronze",
        not missing_provenance and provenance_nulls == 0,
        "_source_system, _source_file и _source_sha256 заполнены",
        f"отсутствуют поля: {missing_provenance}; пустых значений: {provenance_nulls}",
    )

    target_start_silver = pd.to_datetime(target_silver["measurement_start"]).min()
    target_end_silver = pd.to_datetime(target_silver["measurement_start"]).max()
    target_start_gold = pd.to_datetime(target_gold["timestamp"]).min()
    target_end_gold = pd.to_datetime(target_gold["timestamp"]).max()
    freshness_ok = target_start_silver == target_start_gold and target_end_silver == target_end_gold
    add_check(
        checks, "Актуальность", "Временные границы Gold соответствуют Silver",
        freshness_ok,
        f"{target_start_silver} — {target_end_silver}",
        f"{target_start_gold} — {target_end_gold}",
        "проверяется согласованность последнего обработанного набора",
    )

    expected_start = pd.Timestamp(ingest_config["start_date"])
    expected_end = pd.Timestamp(ingest_config["end_date"]) + pd.Timedelta(hours=23)
    weather_start = pd.to_datetime(silver_weather["timestamp"]).min()
    weather_end = pd.to_datetime(silver_weather["timestamp"]).max()
    pm10_coverage_ok = (
        target_start_silver <= expected_start + pd.Timedelta(hours=2)
        and target_end_silver >= expected_end - pd.Timedelta(hours=2)
    )
    weather_coverage_ok = weather_start == expected_start and weather_end == expected_end
    period_ok = pm10_coverage_ok and weather_coverage_ok
    add_check(
        checks, "Актуальность", "Покрытие периода загрузки данными PM10 и погодой",
        period_ok,
        f"период {expected_start} — {expected_end}; PM10 допускает до двух часов на краях",
        f"PM10: {target_start_silver} — {target_end_silver}; погода: {weather_start} — {weather_end}",
    )

    conservation_ok = (
        int(processing_summary["eea_rows_raw"])
        == len(silver_pm10) + len(silver_rejects) + int(processing_summary["duplicate_rows"])
    )
    add_check(
        checks, "Целостность обработки", "Баланс исходных, принятых, отклонённых и дублирующих записей",
        conservation_ok,
        int(processing_summary["eea_rows_raw"]),
        f"принято {len(silver_pm10)} + отклонено {len(silver_rejects)} + дубликаты {processing_summary['duplicate_rows']} = {len(silver_pm10) + len(silver_rejects) + int(processing_summary['duplicate_rows'])}",
    )

    journal_ok = (
        processing_summary["status"] == "success"
        and int(processing_summary["eea_rows_raw"]) == len(bronze_eea)
        and int(processing_summary["eea_rows_valid"]) == len(silver_pm10)
        and int(processing_summary["eea_rows_rejected"]) == len(silver_rejects)
        and int(processing_summary["station_count"]) == len(dim_station)
        and int(processing_summary["weather_rows"]) == len(silver_weather)
        and int(processing_summary["mart_rows"]) == len(gold)
    )
    add_check(
        checks, "Целостность обработки", "Согласованность файловых слоёв с журналом обработки",
        journal_ok, "счётчики processing.sqlite совпадают с фактическими таблицами",
        f"статус журнала={processing_summary['status']}; bronze={len(bronze_eea)}; silver={len(silver_pm10)}; rejects={len(silver_rejects)}; stations={len(dim_station)}; weather={len(silver_weather)}; gold={len(gold)}",
    )

    return checks


def register_lineage(connection, ingest_config, processing_config, target_station):
    eea_url = ingest_config.get("eea", {}).get("url", "")
    weather_url = ingest_config.get("open_meteo", {}).get("url", "")
    eea_raw = processing_config["input"]["eea_zip"]
    weather_raw = processing_config["input"]["weather_json"]
    entries = [
        ("Концентрация PM10", 1, "Источник", "EEA", "внешний набор измерений", "открытые измерения PM10; pollutant code 5", eea_url),
        ("Концентрация PM10", 2, "Загрузка", "ingest.py", eea_raw, "загрузка ZIP-архива и запись операции в load_journal.sqlite", eea_url),
        ("Концентрация PM10", 3, "Исходный слой", "process.py", "data/bronze/eea_pm10.parquet", "табличное представление исходных полей с source_file и SHA-256", eea_url),
        ("Концентрация PM10", 4, "Очищенный слой", "process.py", "data/silver/pm10_measurements.parquet", "почасовые проверенные измерения PM10 после фильтрации и дедупликации", eea_url),
        ("Концентрация PM10", 5, "Витрина", "process.py", "data/gold/mart_pm10_weather.parquet", "измерение PL0140A, дополненное погодными характеристиками по времени", eea_url),
        ("Концентрация PM10", 6, "Представление", "dashboard.py", "http://127.0.0.1:8765/", "предметный дашборд отображает значения PM10 из Gold", ""),
        ("Погодные показатели", 1, "Источник", "Open-Meteo", "исторический погодный API", "почасовые метеорологические ряды для координат Варшавы", weather_url),
        ("Погодные показатели", 2, "Загрузка", "ingest.py", weather_raw, "получение JSON и регистрация операции в load_journal.sqlite", weather_url),
        ("Погодные показатели", 3, "Исходный слой", "process.py", "data/bronze/open_meteo_weather.parquet", "исходные погодные поля и сведения об источнике", weather_url),
        ("Погодные показатели", 4, "Очищенный слой", "process.py", "data/silver/weather_hourly.parquet", "погодные поля с приведёнными названиями и единицами", weather_url),
        ("Погодные показатели", 5, "Витрина", "process.py", "data/gold/mart_pm10_weather.parquet", "погодные значения присоединены к PM10 по временной метке", weather_url),
        ("Погодные показатели", 6, "Представление", "dashboard.py", "http://127.0.0.1:8765/", "погодные факторы доступны в предметном дашборде", ""),
        ("Прогноз PM10", 1, "Входная витрина", "process.py", "data/gold/mart_pm10_weather.parquet", "Gold-витрина служит источником исторических измерений и погодных признаков для прогноза", ""),
        ("Прогноз PM10", 2, "Модель и настройки", "forecast.py; forecast.json", "настройки станции, горизонта и Random Forest", "признаки формируются только из информации, доступной на момент выпуска прогноза", ""),
        ("Прогноз PM10", 3, "Результат", "forecast.py", "data/forecast/predictions.parquet", "сохранённые фактические и прогнозные значения на тестовом периоде", ""),
    ]
    for entity, step_number, step_name, component, object_path, description, source_url in entries:
        connection.execute(
            """INSERT INTO data_lineage
               (entity_name, step_number, step_name, component, object_path, description, source_url, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(entity_name, step_number) DO UPDATE SET
                 step_name=excluded.step_name,
                 component=excluded.component,
                 object_path=excluded.object_path,
                 description=excluded.description,
                 source_url=excluded.source_url,
                 updated_at=excluded.updated_at""",
            (entity, step_number, step_name, component, object_path, description, source_url, now()),
        )
    connection.commit()
    return len(entries)


def register_snapshot(connection, run_id, object_name, relative_path, row_count):
    source_path = ROOT / relative_path
    checksum = sha256_file(source_path)
    previous = connection.execute(
        """SELECT version, checksum, snapshot_path
           FROM object_history WHERE object_name=?
           ORDER BY history_id DESC LIMIT 1""",
        (object_name,),
    ).fetchone()

    if previous is None:
        version = 1
        change_status = "initial"
    elif previous[1] == checksum:
        version = int(previous[0])
        change_status = "unchanged"
    else:
        version = int(previous[0]) + 1
        change_status = "changed"

    snapshot_dir = DATA_DIR / "history" / object_name
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = snapshot_dir / f"v{version:03d}_{checksum[:12]}.parquet"
    if not snapshot_path.is_file():
        temporary = snapshot_path.with_suffix(".parquet.partial")
        try:
            shutil.copy2(source_path, temporary)
            temporary.replace(snapshot_path)
        finally:
            temporary.unlink(missing_ok=True)

    connection.execute(
        """INSERT INTO object_history
           (run_id, object_name, version, change_status, checksum, row_count,
            source_path, snapshot_path, recorded_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (run_id, object_name, version, change_status, checksum, int(row_count),
         relative_path, str(snapshot_path.relative_to(ROOT)), now()),
    )
    connection.commit()
    return version, change_status, checksum, int(row_count), str(snapshot_path.relative_to(ROOT))


def main():
    processing_config = load_json(PROCESSING_CONFIG)
    ingest_config = load_json(INGEST_CONFIG)
    target_station = processing_config["target_station"]["station_id"]

    tables = {}
    table_paths = {
        "bronze_eea": "data/bronze/eea_pm10.parquet",
        "bronze_weather": "data/bronze/open_meteo_weather.parquet",
        "silver_pm10": "data/silver/pm10_measurements.parquet",
        "silver_rejects": "data/silver/pm10_rejected.parquet",
        "silver_weather": "data/silver/weather_hourly.parquet",
        "dim_station": "data/gold/dim_station.parquet",
        "dim_time": "data/gold/dim_time.parquet",
        "gold": "data/gold/mart_pm10_weather.parquet",
    }
    for name, relative_path in table_paths.items():
        tables[name], _ = read_parquet(relative_path)

    processing_summary = load_processing_summary()
    connection = connect_database()
    started = now()
    cursor = connection.execute(
        "INSERT INTO profile_runs (started_at, status) VALUES (?, 'running')",
        (started,),
    )
    run_id = int(cursor.lastrowid)
    connection.commit()

    try:
        checks = build_checks(tables, target_station, processing_summary, ingest_config)
        for item in checks:
            connection.execute(
                """INSERT INTO quality_checks
                   (run_id, category, check_name, status, expected_value,
                    actual_value, details, checked_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (run_id, item["category"], item["check_name"], item["status"],
                 item["expected_value"], item["actual_value"], item["details"], now()),
            )
        lineage_count = register_lineage(connection, ingest_config, processing_config, target_station)

        failed = sum(1 for item in checks if item["status"] != "PASS")
        passed = len(checks) - failed
        history_results = []
        if failed == 0:
            history_objects = [
                ("silver_pm10", "data/silver/pm10_measurements.parquet", len(tables["silver_pm10"])),
                ("dim_station", "data/gold/dim_station.parquet", len(tables["dim_station"])),
                ("mart_pm10_weather", "data/gold/mart_pm10_weather.parquet", len(tables["gold"])),
            ]
            for object_name, relative_path, row_count in history_objects:
                history_results.append(register_snapshot(
                    connection, run_id, object_name, relative_path, row_count
                ))

        status = "success" if failed == 0 else "failed"
        connection.execute(
            """UPDATE profile_runs SET finished_at=?, status=?, checks_total=?,
               checks_passed=?, checks_failed=? WHERE run_id=?""",
            (now(), status, len(checks), passed, failed, run_id),
        )
        connection.commit()

        print("Профильная проверка завершена." if status == "success" else "Профильная проверка завершена с ошибками.")
        print(f"Проверок качества: {len(checks)}; пройдено: {passed}; ошибок: {failed}")
        for item in checks:
            print(f"{item['status']} | {item['category']} | {item['check_name']} | ожидалось: {item['expected_value']} | получено: {item['actual_value']}")
        print(f"Записей Data Lineage: {lineage_count}")
        if history_results:
            print("История изменений:")
            for object_name, result in zip(["silver_pm10", "dim_station", "mart_pm10_weather"], history_results):
                version, change_status, checksum, row_count, snapshot_path = result
                print(f"{object_name} | версия {version} | {change_status} | строк: {row_count} | SHA-256: {checksum[:16]}... | {snapshot_path}")
        else:
            print("История снимков не обновлена: сначала необходимо устранить ошибки качества.")
        print(f"База профильных проверок: {PROFILE_DB}")
        return 0 if status == "success" else 1

    except Exception as error:
        connection.execute(
            "UPDATE profile_runs SET finished_at=?, status='failed', error=? WHERE run_id=?",
            (now(), str(error), run_id),
        )
        connection.commit()
        print(f"Ошибка профильной проверки: {error}")
        raise
    finally:
        connection.close()


if __name__ == "__main__":
    raise SystemExit(main())

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PIPELINE = [
    ("Получение исходных данных", "ingest.py"),
    ("Обработка и формирование слоёв", "process.py"),
    ("Контроль качества, происхождение и история", "profile.py"),
    ("Построение и проверка прогноза", "forecast.py"),
]


def run_step(title, script):
    script_path = ROOT / script
    if not script_path.is_file():
        print(f"Не найден обязательный файл: {script}")
        return 2

    print(f"\n--- {title} ---")
    result = subprocess.run([sys.executable, str(script_path)], cwd=ROOT)
    if result.returncode != 0:
        print(f"Конвейер остановлен: {script} завершился с кодом {result.returncode}.")
        return result.returncode
    return 0


def main():
    parser = argparse.ArgumentParser(description="Полный запуск системы экологического мониторинга")
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="после завершения обработки и прогноза запустить веб-дашборды",
    )
    args = parser.parse_args()

    for title, script in PIPELINE:
        code = run_step(title, script)
        if code != 0:
            return code

    required_outputs = [
        ROOT / "data" / "gold" / "mart_pm10_weather.parquet",
        ROOT / "data" / "meta" / "profile.sqlite",
        ROOT / "data" / "forecast" / "metrics.json",
        ROOT / "data" / "forecast" / "predictions.parquet",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required_outputs if not path.is_file()]
    if missing:
        print("Не сформированы обязательные результаты: " + ", ".join(missing))
        return 1

    print("\nПолный конвейер завершился успешно.")
    print("Сформированы Gold-витрина, результаты профильного контроля и прогноз.")

    if args.dashboard:
        return run_step("Запуск предметного и операционного дашбордов", "dashboard.py")

    print("Для просмотра дашбордов выполните: python dashboard.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

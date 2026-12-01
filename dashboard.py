import html
import json
import sqlite3
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pandas as pd
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MART_PATH = DATA_DIR / "gold" / "mart_pm10_weather.parquet"
LOAD_DB = DATA_DIR / "meta" / "load_journal.sqlite"
PROCESS_DB = DATA_DIR / "meta" / "processing.sqlite"
HOST = "127.0.0.1"
PORT = 8765
PLOTLY_JS = get_plotlyjs()


def load_mart():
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

    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    return frame


def to_json_rows(frame):
    columns = [
        "timestamp", "pm10_ug_m3", "temperature_c", "relative_humidity_pct",
        "precipitation_mm", "pressure_hpa", "wind_speed_ms", "wind_direction_deg"
    ]
    rows = []
    for record in frame[columns].to_dict(orient="records"):
        row = {}
        for key, value in record.items():
            if pd.isna(value):
                row[key] = None
            elif key == "timestamp":
                row[key] = pd.Timestamp(value).isoformat()
            else:
                row[key] = float(value)
        rows.append(row)
    return json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def make_subject_dashboard(frame, query=None):
    rows_json = to_json_rows(frame)
    first_day = frame["timestamp"].min().date().isoformat()
    last_day = frame["timestamp"].max().date().isoformat()
    query = query or {}

    def query_value(name, default):
        value = query.get(name, [default])[0]
        return value if isinstance(value, str) else default

    date_from = query_value("date_from", first_day)
    date_to = query_value("date_to", last_day)
    try:
        if not (first_day <= date_from <= last_day):
            date_from = first_day
        if not (first_day <= date_to <= last_day):
            date_to = last_day
    except TypeError:
        date_from, date_to = first_day, last_day
    try:
        hour_from = max(0, min(23, int(query_value("hour_from", "0"))))
        hour_to = max(0, min(23, int(query_value("hour_to", "23"))))
    except ValueError:
        hour_from, hour_to = 0, 23
    if hour_from > hour_to:
        hour_from, hour_to = 0, 23

    station_id = str(frame["station_id"].iloc[0])
    station_name = "Warszawa, Al. Niepodległości 227/233"
    page = f'''<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="60">
<title>Предметный дашборд — экологический мониторинг</title>
<script>{PLOTLY_JS}</script>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#f4f6f8;color:#202833;font:15px Arial,sans-serif}}
header{{background:#163b50;color:white;padding:22px 4vw}} header h1{{margin:0 0 7px;font-size:25px}}
header p{{margin:0;color:#d9e5eb}} main{{max-width:1180px;margin:22px auto;padding:0 18px}}
.panel{{background:white;border:1px solid #dfe5e9;border-radius:10px;padding:17px;margin-bottom:16px}}
.filters{{display:flex;flex-wrap:wrap;gap:14px;align-items:end}} label{{display:flex;flex-direction:column;gap:5px;font-size:13px;color:#46535f}}
input{{padding:8px;border:1px solid #bbc6ce;border-radius:6px;color:#202833}}
button{{background:#176b87;border:0;border-radius:6px;color:white;padding:10px 17px;cursor:pointer}}
button:hover{{background:#12566d}} .cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:16px}}
.card{{background:white;border:1px solid #dfe5e9;border-radius:10px;padding:15px}} .card span{{display:block;color:#63717d;font-size:13px;margin-bottom:8px}}
.card strong{{font-size:25px}} .chart{{background:white;border:1px solid #dfe5e9;border-radius:10px;padding:8px;margin-bottom:15px}}
.note{{font-size:13px;color:#596773;line-height:1.5}} @media(max-width:760px){{.cards{{grid-template-columns:repeat(2,1fr)}}}}
</style>
</head>
<body>
<header><h1>Экологический мониторинг — концентрация PM10</h1>
<p>Предметный дашборд · станция {html.escape(station_id)} · {html.escape(station_name)} · январь 2022 года</p></header>
<main>
<div class="panel"><div class="filters">
<label>Дата с<input id="dateFrom" type="date" value="{date_from}"></label>
<label>Дата по<input id="dateTo" type="date" value="{date_to}"></label>
<label>Час с<input id="hourFrom" type="number" min="0" max="23" value="{hour_from}"></label>
<label>Час по<input id="hourTo" type="number" min="0" max="23" value="{hour_to}"></label>
<button onclick="updateDashboard()">Применить фильтры</button>
<button onclick="resetFilters()">Сбросить</button>
</div></div>
<div class="cards">
<div class="card"><span>Измерений в выборке</span><strong id="count">—</strong></div>
<div class="card"><span>Средняя PM10, мкг/м³</span><strong id="average">—</strong></div>
<div class="card"><span>Минимальная PM10, мкг/м³</span><strong id="minimum">—</strong></div>
<div class="card"><span>Максимальная PM10, мкг/м³</span><strong id="maximum">—</strong></div>
</div>
<div class="chart"><h3>Изменение концентрации PM10 во времени</h3><div id="pm10Time" style="height:390px"></div></div>
<div class="chart"><h3>Средняя концентрация PM10 по часу суток</h3><div id="pm10Hour" style="height:330px"></div></div>
<div class="chart"><h3>Влияние скорости ветра на концентрацию PM10</h3><div id="pm10Wind" style="height:330px"></div></div>
<div class="panel note">Источник концентрации PM10 — EEA. Погодные параметры получены из Open-Meteo. Погодная точка является ближайшей расчётной ячейкой модели, а не датчиком на площадке станции. Фильтры и графики рассчитываются по текущей Gold-витрине. Страница автоматически обновляется каждые 60 секунд и перечитывает текущую Gold-витрину.</div>
</main>
<script>
const DATA = {rows_json};
function filteredRows() {{
 const d1=document.getElementById('dateFrom').value, d2=document.getElementById('dateTo').value;
 const h1=Number(document.getElementById('hourFrom').value), h2=Number(document.getElementById('hourTo').value);
 if (!d1 || !d2 || d1>d2 || h1<0 || h2>23 || h1>h2) throw new Error('Проверьте диапазон дат и часов.');
 const params=new URLSearchParams({{date_from:d1,date_to:d2,hour_from:String(h1),hour_to:String(h2)}});
 history.replaceState(null,'',location.pathname+'?'+params.toString());
 return DATA.filter(r=>{{const day=r.timestamp.slice(0,10); const hour=Number(r.timestamp.slice(11,13)); return day>=d1 && day<=d2 && hour>=h1 && hour<=h2;}});
}}
function updateDashboard() {{
 let rows;
 try {{ rows=filteredRows(); document.getElementById('filterError')?.remove(); }}
 catch(e) {{ let n=document.getElementById('filterError'); if(!n){{n=document.createElement('p');n.id='filterError';n.style.color='#b42318';document.querySelector('.filters').appendChild(n);}} n.textContent=e.message; return; }}
 const vals=rows.map(r=>r.pm10_ug_m3).filter(v=>v!==null && Number.isFinite(v));
 const avg=vals.length?vals.reduce((a,b)=>a+b,0)/vals.length:null;
 document.getElementById('count').textContent=String(vals.length);
 document.getElementById('average').textContent=avg===null?'—':avg.toFixed(2);
 document.getElementById('minimum').textContent=vals.length?Math.min(...vals).toFixed(2):'—';
 document.getElementById('maximum').textContent=vals.length?Math.max(...vals).toFixed(2):'—';
 Plotly.react('pm10Time',[{{x:rows.map(r=>r.timestamp),y:rows.map(r=>r.pm10_ug_m3),type:'scatter',mode:'lines',name:'PM10',line:{{color:'#176b87',width:1.5}}}}],{{title:'Изменение концентрации PM10 во времени',xaxis:{{title:'Время',rangeslider:{{visible:true}}}},yaxis:{{title:'PM10, мкг/м³'}},margin:{{l:65,r:25,t:55,b:55}}}},{{responsive:true,displaylogo:false}});
 const byHour=Array.from({{length:24}},()=>[]); rows.forEach(r=>{{if(r.pm10_ug_m3!==null)byHour[Number(r.timestamp.slice(11,13))].push(r.pm10_ug_m3);}});
 const hours=byHour.map((a,i)=>({{hour:i,avg:a.length?a.reduce((x,y)=>x+y,0)/a.length:null}}));
 Plotly.react('pm10Hour',[{{x:hours.map(x=>x.hour),y:hours.map(x=>x.avg),type:'bar',marker:{{color:'#397e69'}},name:'Средняя PM10'}}],{{title:'Средняя концентрация по часу суток',xaxis:{{title:'Час суток'}} ,yaxis:{{title:'PM10, мкг/м³'}},margin:{{l:65,r:25,t:55,b:55}}}},{{responsive:true,displaylogo:false}});
 const scatter=rows.filter(r=>r.wind_speed_ms!==null && r.pm10_ug_m3!==null);
 Plotly.react('pm10Wind',[{{x:scatter.map(r=>r.wind_speed_ms),y:scatter.map(r=>r.pm10_ug_m3),type:'scatter',mode:'markers',name:'Наблюдения',marker:{{color:'#b87932',size:7,opacity:.75}},text:scatter.map(r=>r.timestamp)}}],{{title:'PM10 и скорость ветра',xaxis:{{title:'Скорость ветра, м/с'}},yaxis:{{title:'PM10, мкг/м³'}},margin:{{l:65,r:25,t:55,b:55}}}},{{responsive:true,displaylogo:false}});
}}
function resetFilters() {{document.getElementById('dateFrom').value='{first_day}';document.getElementById('dateTo').value='{last_day}';document.getElementById('hourFrom').value=0;document.getElementById('hourTo').value=23;updateDashboard();}}
updateDashboard();
</script>
</body></html>'''
    return page


def read_sqlite(db_path, query, params=()):
    if not db_path.is_file():
        return []
    try:
        with sqlite3.connect(db_path) as connection:
            connection.row_factory = sqlite3.Row
            return [dict(row) for row in connection.execute(query, params).fetchall()]
    except sqlite3.Error as error:
        return [{"error": str(error)}]


def render_table(rows, columns, headers):
    if not rows:
        return "<p>Записей пока нет.</p>"
    header_html = "".join(f"<th>{html.escape(label)}</th>" for label in headers)
    body = []
    for row in rows:
        cells = []
        for key in columns:
            value = row.get(key)
            if value is None:
                value = ""
            cells.append(f"<td>{html.escape(str(value))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<div class='table-wrap'><table><thead><tr>{header_html}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def make_operations_dashboard():
    load_runs = read_sqlite(
        LOAD_DB,
        "SELECT run_id, started_at, finished_at, status FROM runs ORDER BY run_id DESC LIMIT 10"
    )
    load_operations = read_sqlite(
        LOAD_DB,
        """SELECT run_id, source, period, status, attempts, items_count,
                  items_type, bytes_written, error, created_at
           FROM operations ORDER BY operation_id DESC LIMIT 20"""
    )
    load_counts = read_sqlite(
        LOAD_DB,
        "SELECT status, COUNT(*) AS amount FROM operations GROUP BY status"
    )
    process_runs = read_sqlite(
        PROCESS_DB,
        """SELECT run_id, started_at, status, eea_rows_raw, eea_rows_valid,
                  eea_rows_rejected, duplicate_rows, station_count, weather_rows,
                  target_station_rows, mart_rows, error
           FROM processing_runs ORDER BY run_id DESC LIMIT 10"""
    )

    count_map = {row.get("status"): row.get("amount", 0) for row in load_counts}
    latest_load = load_runs[0].get("status", "нет данных") if load_runs else "нет данных"
    latest_process = process_runs[0].get("status", "нет данных") if process_runs else "нет данных"
    latest_metrics = process_runs[0] if process_runs else {}
    refreshed = datetime.now(timezone.utc).astimezone().strftime("%d.%m.%Y %H:%M:%S")

    cards = [
        ("Последняя загрузка", latest_load),
        ("Последняя обработка", latest_process),
        ("Успешные операции загрузки", count_map.get("success", 0)),
        ("Пропущенные операции", count_map.get("skipped", 0)),
        ("Ошибочные операции", count_map.get("failed", 0)),
        ("Принято измерений PM10", latest_metrics.get("eea_rows_valid", "—")),
        ("Отклонено измерений", latest_metrics.get("eea_rows_rejected", "—")),
        ("Станций в Silver", latest_metrics.get("station_count", "—")),
        ("Строк Gold-витрины", latest_metrics.get("mart_rows", "—")),
    ]
    cards_html = "".join(
        f"<div class='card'><span>{html.escape(str(label))}</span><strong>{html.escape(str(value))}</strong></div>"
        for label, value in cards
    )

    page = f'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="60">
<title>Операционный дашборд — экологический мониторинг</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f4f6f8;color:#202833;font:15px Arial,sans-serif}}
header{{background:#163b50;color:white;padding:22px 4vw}}header h1{{margin:0 0 7px;font-size:25px}}header p{{margin:0;color:#d9e5eb}}
main{{max-width:1250px;margin:22px auto;padding:0 18px}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:18px}}
.card,.panel{{background:white;border:1px solid #dfe5e9;border-radius:10px;padding:15px}}.card span{{display:block;color:#63717d;font-size:13px;margin-bottom:8px}}
.card strong{{font-size:22px}}.panel{{margin-bottom:16px}}h2{{font-size:19px;margin:0 0 12px}}.table-wrap{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border-bottom:1px solid #e6eaed;padding:9px;text-align:left;white-space:nowrap}}th{{background:#edf2f5;color:#35434d}}
.note{{color:#596773;font-size:13px}}@media(max-width:850px){{.cards{{grid-template-columns:repeat(2,1fr)}}}}
</style></head><body>
<header><h1>Состояние конвейера данных</h1><p>Операционный дашборд · обновлено {refreshed}</p></header>
<main>
<div class="cards">{cards_html}</div>
<div class="panel"><h2>Последние запуски загрузки</h2>{render_table(load_runs, ['run_id','started_at','finished_at','status'], ['Запуск','Начало','Окончание','Статус'])}</div>
<div class="panel"><h2>Последние операции получения данных</h2>{render_table(load_operations, ['run_id','source','period','status','attempts','items_count','items_type','bytes_written','error'], ['Запуск','Источник','Период','Статус','Попытки','Количество','Тип','Байт записано','Ошибка'])}</div>
<div class="panel"><h2>Последние запуски обработки</h2>{render_table(process_runs, ['run_id','started_at','status','eea_rows_raw','eea_rows_valid','eea_rows_rejected','duplicate_rows','station_count','weather_rows','target_station_rows','mart_rows','error'], ['Запуск','Время','Статус','EEA всего','Silver PM10','Отклонено','Дубликаты','Станции','Погода','Станция PL0140A','Gold','Ошибка'])}</div>
<div class="panel note">Данные берутся непосредственно из load_journal.sqlite и processing.sqlite. Страница автоматически перечитывает журналы каждые 60 секунд. Предметный дашборд при каждом обновлении заново читает текущую Gold-витрину.</div>
</main></body></html>'''
    return page


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            parsed = urlsplit(self.path)
            if parsed.path in ("/", "/index.html"):
                page = make_subject_dashboard(load_mart(), parse_qs(parsed.query))
            elif parsed.path in ("/ops", "/ops.html"):
                page = make_operations_dashboard()
            else:
                page = "<html lang=\"ru\"><meta charset=\"utf-8\"><h1>Страница не найдена</h1></html>"
                self.send_response(404)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(page.encode("utf-8"))
                return

            content = page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)
        except Exception as error:
            content = (
                "<html lang=\"ru\"><meta charset=\"utf-8\"><body>"
                "<h2>Не удалось сформировать дашборд</h2><p>"
                + html.escape(str(error))
                + "</p><p>Проверьте, что предыдущие этапы выполнены.</p></body></html>"
            ).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    def log_message(self, format_string, *args):
        print("Дашборд:", format_string % args)


def main():
    if not MART_PATH.is_file():
        raise FileNotFoundError(
            f"не найдена витрина {MART_PATH}; сначала выполните python process.py"
        )
    server = ThreadingHTTPServer((HOST, PORT), DashboardHandler)
    print("Сервер дашбордов запущен.")
    print(f"Предметный дашборд: http://{HOST}:{PORT}/")
    print(f"Операционный дашборд: http://{HOST}:{PORT}/ops")
    print("Страницы обновляются каждые 60 секунд.")
    print("Для остановки нажмите Ctrl+C.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Сервер дашбордов остановлен.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

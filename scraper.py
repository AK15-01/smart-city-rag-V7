"""
scraper.py - 爬取交通站点 + 天气数据
数据源：
  - 交通：overpass API (OpenStreetMap，完全免费，无需key)
  - 天气：open-meteo.com（完全免费，无需key）
用法：python src/scraper.py
"""

import requests
import json
import os
import time
from datetime import datetime

DATA_DIR = os.path.join(os.path.dirname(__file__), "../data")
os.makedirs(DATA_DIR, exist_ok=True)

# ─── 城市配置（可扩展）───────────────────────────────────────────
CITIES = {
    "杭州": {"lat": 30.2741, "lon": 120.1551, "bbox": "29.9,119.7,30.6,120.7"},
    "上海": {"lat": 31.2304, "lon": 121.4737, "bbox": "30.7,121.0,31.6,121.9"},
    "北京": {"lat": 39.9042, "lon": 116.4074, "bbox": "39.4,115.9,40.4,117.0"},
}
TARGET_CITY = "杭州"  # 修改这里切换城市


# ─── 1. 爬交通站点（地铁/公交/火车站）────────────────────────────
def fetch_transit_stations(city_name: str) -> list[dict]:
    """用 Overpass API 爬 OpenStreetMap 的公共交通站点"""
    city = CITIES[city_name]
    bbox = city["bbox"]  # south,west,north,east

    query = f"""
    [out:json][timeout:30];
    (
      node["railway"="station"]({bbox});
      node["railway"="subway_entrance"]({bbox});
      node["public_transport"="stop_position"]({bbox});
      node["amenity"="bus_station"]({bbox});
    );
    out body;
    """

    print(f"[交通] 正在爬取 {city_name} 站点数据...")
    try:
        resp = requests.post(
            "https://overpass-api.de/api/interpreter",
            data={"data": query},
            timeout=40,
        )
        resp.raise_for_status()
        elements = resp.json().get("elements", [])

        stations = []
        for el in elements:
            tags = el.get("tags", {})
            name = tags.get("name") or tags.get("name:zh") or tags.get("name:en")
            if not name:
                continue
            stations.append(
                {
                    "id": el["id"],
                    "name": name,
                    "type": tags.get("railway") or tags.get("public_transport") or tags.get("amenity", "站点"),
                    "lat": el.get("lat"),
                    "lon": el.get("lon"),
                    "lines": tags.get("line") or tags.get("network", ""),
                    "operator": tags.get("operator", ""),
                    "city": city_name,
                }
            )

        print(f"[交通] 获取到 {len(stations)} 个站点")
        return stations

    except Exception as e:
        print(f"[交通] 爬取失败: {e}")
        return []


# ─── 2. 爬天气数据（当前+7天预报）────────────────────────────────
def fetch_weather(city_name: str) -> dict:
    """用 open-meteo.com 免费API获取天气（无需key）"""
    city = CITIES[city_name]
    lat, lon = city["lat"], city["lon"]

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code,precipitation",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,weather_code",
        "timezone": "Asia/Shanghai",
        "forecast_days": 7,
    }

    print(f"[天气] 正在获取 {city_name} 天气数据...")
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        raw = resp.json()

        # 天气代码映射
        wmo_codes = {
            0: "晴天", 1: "基本晴朗", 2: "局部多云", 3: "阴天",
            45: "雾", 48: "冻雾", 51: "小毛毛雨", 53: "中毛毛雨",
            61: "小雨", 63: "中雨", 65: "大雨",
            71: "小雪", 73: "中雪", 75: "大雪",
            80: "阵雨", 81: "中阵雨", 82: "强阵雨",
            95: "雷雨", 99: "强雷暴",
        }

        current = raw.get("current", {})
        daily = raw.get("daily", {})

        weather = {
            "city": city_name,
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "current": {
                "temperature": current.get("temperature_2m"),
                "humidity": current.get("relative_humidity_2m"),
                "wind_speed": current.get("wind_speed_10m"),
                "precipitation": current.get("precipitation"),
                "condition": wmo_codes.get(current.get("weather_code", 0), "未知"),
            },
            "forecast": [],
        }

        dates = daily.get("time", [])
        for i, date in enumerate(dates):
            weather["forecast"].append(
                {
                    "date": date,
                    "max_temp": daily["temperature_2m_max"][i],
                    "min_temp": daily["temperature_2m_min"][i],
                    "precipitation": daily["precipitation_sum"][i],
                    "condition": wmo_codes.get(daily["weather_code"][i], "未知"),
                }
            )

        print(f"[天气] 当前 {city_name}：{weather['current']['condition']}，{weather['current']['temperature']}°C")
        return weather

    except Exception as e:
        print(f"[天气] 获取失败: {e}")
        return {}


# ─── 3. 保存数据 + 转换为RAG文本块 ───────────────────────────────
def save_and_chunk(stations: list, weather: dict, city_name: str) -> list[str]:
    """把数据保存为JSON，同时生成适合RAG的自然语言文本块"""

    # 保存原始JSON
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    json_path = os.path.join(DATA_DIR, f"{city_name}_data_{ts}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"stations": stations, "weather": weather}, f, ensure_ascii=False, indent=2)
    print(f"[保存] 原始数据 → {json_path}")

    # 生成RAG文本块
    chunks = []

    # 天气块
    if weather:
        c = weather["current"]
        chunk = (
            f"【{city_name}天气实况】更新时间：{weather['updated_at']}\n"
            f"当前天气：{c['condition']}，气温{c['temperature']}°C，"
            f"湿度{c['humidity']}%，风速{c['wind_speed']}km/h，"
            f"降水量{c['precipitation']}mm\n"
        )
        for f_day in weather.get("forecast", []):
            chunk += (
                f"{f_day['date']}：{f_day['condition']}，"
                f"{f_day['min_temp']}~{f_day['max_temp']}°C，"
                f"降水{f_day['precipitation']}mm\n"
            )
        chunks.append(chunk)

    # 交通站点块（每50个站点一块，避免太长）
    batch_size = 50
    for i in range(0, len(stations), batch_size):
        batch = stations[i : i + batch_size]
        lines = [f"【{city_name}交通站点信息】（第{i//batch_size+1}批）"]
        for s in batch:
            line = f"- {s['name']}：类型={s['type']}"
            if s["lines"]:
                line += f"，线路={s['lines']}"
            if s["operator"]:
                line += f"，运营方={s['operator']}"
            line += f"，坐标=({s['lat']:.4f},{s['lon']:.4f})"
            lines.append(line)
        chunks.append("\n".join(lines))

    # 保存文本块
    txt_path = os.path.join(DATA_DIR, f"{city_name}_chunks_{ts}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n\n---\n\n".join(chunks))
    print(f"[保存] RAG文本块 → {txt_path}（共{len(chunks)}块）")

    return chunks


# ─── 主流程 ──────────────────────────────────────────────────────
def main():
    print("=" * 50)
    print(f"开始爬取 {TARGET_CITY} 城市数据")
    print("=" * 50)

    stations = fetch_transit_stations(TARGET_CITY)
    time.sleep(1)  # 礼貌性延迟
    weather = fetch_weather(TARGET_CITY)

    if not stations and not weather:
        print("⚠️  所有数据源获取失败，请检查网络连接")
        return

    chunks = save_and_chunk(stations, weather, TARGET_CITY)

    print("\n✅ 数据爬取完成！")
    print(f"   站点数：{len(stations)}")
    print(f"   RAG文本块：{len(chunks)} 块")
    print(f"   数据目录：{os.path.abspath(DATA_DIR)}")
    print("\n下一步：python src/rag_engine.py")


if __name__ == "__main__":
    main()
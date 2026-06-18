import os
import requests
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Конфигурация
output_dir = "data/missing_images"
os.makedirs(output_dir, exist_ok=True)

source_ids = [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
channels = {8:94, 9:131, 10: 171, 11: 193, 12: 211, 13: 304, 14: 335, 15:1600, 16:1700, 17:4500, 18:"continuum", 19:"magnetogram"}

def create_session_with_retries():
    session = requests.Session()
    retry_strategy = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session

def get_image_id(timestamp: pd.Timestamp, source_id: int) -> str | None:
    date_str = timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")
    url = f"https://api.helioviewer.org/v2/getClosestImage/?date={date_str}&sourceId={source_id}"
    try:
        session = create_session_with_retries()
        resp = session.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data.get("id")
    except Exception as e:
        print(f"Ошибка запроса getClosestImage для {date_str} sourceId={source_id}: {e}")
        return None

def download_image(image_id: str, save_path: str):
    if os.path.exists(save_path):
        return
    url = f"https://api.helioviewer.org/v2/downloadImage/?id={image_id}&scale=16"
    try:
        session = create_session_with_retries()
        r = session.get(url, timeout=30)
        r.raise_for_status()
        with open(save_path, "wb") as f:
            f.write(r.content)
    except Exception as e:
        print(f"Не удалось скачать изображение id={image_id}: {e}")

def download_one(ts: pd.Timestamp, sid: int):
    time.sleep(0.1)
    if sid in [18, 19]:
        prefix = "HMI"
    else:
        prefix = "AIA"
    fname = f"{ts.strftime('%Y%m%d_%H%M%S')}_{prefix}_{channels[sid]}.jpg"
    save_path = os.path.join(output_dir, fname)
    if os.path.exists(save_path):
        return
    image_id = get_image_id(ts, sid)
    if image_id is None:
        print(f"Нет изображения для {ts} sourceId={sid}")
        return
    download_image(image_id, save_path)

def download_images_from_df(df: pd.DataFrame, max_workers=8):
    tasks = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for ts in df["timestamp"]:
            for sid in source_ids:
                tasks.append(executor.submit(download_one, ts, sid))
        for future in tqdm(as_completed(tasks), total=len(tasks)):
            try:
                future.result()
            except Exception as e:
                print(f"Ошибка в задаче: {e}")

def check_missing_layers(df, output_dir="data/missing_images"):
    """Проверяет отсутствующие слои изображений"""
    missing_data = []
    
    for timestamp in df["timestamp"]:
        date_str = timestamp.strftime('%Y%m%d_%H%M%S')
        expected_files = []
        missing_files = []
        
        for sid in source_ids:
            if sid in [18, 19]:
                prefix = "HMI"
            else:
                prefix = "AIA"
                
            expected_file = f"{date_str}_{prefix}_{channels[sid]}.jpg"
            expected_files.append(expected_file)
            
            file_path = os.path.join(output_dir, expected_file)
            if not os.path.exists(file_path):
                missing_files.append(expected_file)
        
        if missing_files:
            missing_data.append({
                'timestamp': timestamp,
                'expected': len(expected_files),
                'missing': len(missing_files),
                'missing_files': missing_files
            })
    
    return pd.DataFrame(missing_data)

# Загрузка данных и запуск
df = pd.read_csv("gec.csv", sep=r',')
df = df[df['Hour'] == 12]
df["timestamp"] = pd.to_datetime(df[["Year", "Month", "Day", "Hour"]], utc=True)

df = df[["timestamp", "igsg"]].rename(columns={"igsg": "gec"})
df = df[df["timestamp"].between("2025-11-23", "2026-01-01")].reset_index(drop=True)

download_images_from_df(df)

# Использование после загрузки
missing_df = check_missing_layers(df)
print(f"Всего записей: {len(df)}")
print(f"Полностью загружено: {len(df) - len(missing_df)}")
print(f"С пропущенными файлами: {len(missing_df)}")

if not missing_df.empty:
    print("\nПропущенные файлы по датам:")
    for idx, row in missing_df.iterrows():
        print(f"{row['timestamp']}: {len(row['missing_files'])} пропущенных файлов")
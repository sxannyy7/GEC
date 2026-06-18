from __future__ import annotations

import argparse
import json
import re
import shutil
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import drms
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import zoom
from tqdm import tqdm

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None

# --------------------------- CONFIG ---------------------------

JSOC_EMAIL = "example@mail.com"

INPUT_CSV_CANDIDATES = ["../gec.csv"]

OUTPUT_DIR = Path("AIA_data_jsoc_cutout_256")
TMP_DIR = OUTPUT_DIR / "_tmp_jsoc_downloads"

SEARCH_WINDOW_MINUTES = 10
MAX_EXPORT_RETRIES = 2
REQUEST_SLEEP_SECONDS = 0.5  # задержка между запросами в одном потоке
DRMS_DOWNLOAD_TIMEOUT_SECONDS = 300
DRMS_WAIT_SLEEP_SECONDS = None
DRMS_WAIT_RETRIES_NOTFOUND = 10

MAX_WORKERS = 4                # количество параллельных потоков (строк CSV)
MAX_CONCURRENT_EXPORTS = 1     # JSOC стабильнее при одном активном export request на email
MAX_BATCH_EXPORT_FILES = 2

DEBUG_METADATA_PRINT = False
SAVE_EVERY_ROWS = 10
LOG_EXISTING_FILES = False
USE_OPENCV_RESIZE = True
BATCH_METADATA_BY_GROUP = True
BATCH_EXPORT_ALL_WAVELENGTHS = False

FINAL_SIZE = 256
DISK_MARGIN = 1.02
BATCH_OBS_TOLERANCE_SECONDS = 90.0
BATCH_MIN_SPARE_PIXELS = 4.0

# False = мягкий режим: берём QUALITY == 0 или QUALITY == NaN,
#         но дополнительно проверяем геометрию диска и данные FITS.
# True  = строгий режим: берём только QUALITY == 0.
REQUIRE_QUALITY_ZERO = False
DROP_DUPLICATE_TIMESTAMPS = True

WAVELENGTHS = {
    "euv": ["94", "131", "171", "193", "211", "304", "335"],
    "uv": ["1600", "1700"],
    "vis": ["4500"],
}

KEYS = ["T_REC", "T_OBS", "WAVELNTH", "QUALITY", "R_SUN", "X0_MP", "Y0_MP"]

LOG_CSV = OUTPUT_DIR / "download_log.csv"
META_CSV = OUTPUT_DIR / "selected_metadata.csv"
META_JSON = OUTPUT_DIR / "selected_metadata.json"

export_semaphore = threading.Semaphore(MAX_CONCURRENT_EXPORTS)

# --------------------------------------------------------------


def refresh_runtime_paths() -> None:
    global TMP_DIR, LOG_CSV, META_CSV, META_JSON
    TMP_DIR = OUTPUT_DIR / "_tmp_jsoc_downloads"
    LOG_CSV = OUTPUT_DIR / "download_log.csv"
    META_CSV = OUTPUT_DIR / "selected_metadata.csv"
    META_JSON = OUTPUT_DIR / "selected_metadata.json"


def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download AIA FITS cutouts for timestamps from a GEC CSV."
    )
    parser.add_argument(
        "--input-csv",
        default=INPUT_CSV_CANDIDATES[0],
        help="Path to the input CSV with timestamps.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR),
        help="Directory for output FITS files and progress logs.",
    )
    parser.add_argument(
        "--jsoc-email",
        default=JSOC_EMAIL,
        help="Registered JSOC email used for export requests.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=MAX_WORKERS,
        help="Number of worker threads processing CSV rows.",
    )
    parser.add_argument(
        "--max-concurrent-exports",
        type=int,
        default=MAX_CONCURRENT_EXPORTS,
        help="Maximum simultaneous JSOC export requests in this process.",
    )
    parser.add_argument(
        "--max-batch-export-files",
        type=int,
        default=MAX_BATCH_EXPORT_FILES,
        help="Maximum number of wavelengths per batch export request.",
    )
    parser.add_argument(
        "--download-timeout",
        type=int,
        default=DRMS_DOWNLOAD_TIMEOUT_SECONDS,
        help="Timeout in seconds for drms result.download(...).",
    )
    return parser.parse_args()


def configure_runtime(args: argparse.Namespace) -> None:
    global JSOC_EMAIL
    global INPUT_CSV_CANDIDATES
    global OUTPUT_DIR
    global MAX_WORKERS
    global MAX_CONCURRENT_EXPORTS
    global MAX_BATCH_EXPORT_FILES
    global DRMS_DOWNLOAD_TIMEOUT_SECONDS
    global export_semaphore

    JSOC_EMAIL = args.jsoc_email.strip()
    INPUT_CSV_CANDIDATES = [str(Path(args.input_csv))]
    OUTPUT_DIR = Path(args.output_dir)
    MAX_WORKERS = int(args.max_workers)
    MAX_CONCURRENT_EXPORTS = int(args.max_concurrent_exports)
    MAX_BATCH_EXPORT_FILES = int(args.max_batch_export_files)
    DRMS_DOWNLOAD_TIMEOUT_SECONDS = int(args.download_timeout)

    refresh_runtime_paths()
    export_semaphore = threading.Semaphore(MAX_CONCURRENT_EXPORTS)


def wavelength_group(wavelength: str) -> str:
    if wavelength in WAVELENGTHS["euv"]:
        return "euv"
    if wavelength in WAVELENGTHS["uv"]:
        return "uv"
    if wavelength in WAVELENGTHS["vis"]:
        return "vis"
    raise ValueError(f"Unknown wavelength: {wavelength}")


def series_for_wavelength(wavelength: str) -> str:
    group = wavelength_group(wavelength)
    if group == "euv":
        return "aia.lev1_euv_12s"
    if group == "uv":
        return "aia.lev1_uv_24s"
    return "aia.lev1_vis_1h"


def all_wavelengths() -> Iterable[str]:
    return WAVELENGTHS["euv"] + WAVELENGTHS["uv"] + WAVELENGTHS["vis"]


def read_gec_csv() -> pd.DataFrame:
    for name in INPUT_CSV_CANDIDATES:
        path = Path(name)
        if path.exists():
            print(f"Reading {name}...")
            try:
                return pd.read_csv(path, sep=None, engine="python")
            except Exception:
                return pd.read_csv(path)
    raise FileNotFoundError(
        f"None of {INPUT_CSV_CANDIDATES} found in current directory"
    )


def parse_obs_time(value: Any) -> Optional[datetime]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip()
    if not s or s.lower() == "nan":
        return None
    s = s.replace("Z", "").replace("_TAI", "").replace("_UTC", "")
    s = s.replace(".", "-", 2) if "_" in s and "T" not in s else s
    s = s.replace("_", "T")
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def parse_gec_row_time(row: pd.Series) -> datetime:
    required = ["Year", "Month", "Day", "Hour", "Minute"]
    if all(col in row.index for col in required):
        return datetime(
            int(row["Year"]),
            int(row["Month"]),
            int(row["Day"]),
            int(row["Hour"]),
            int(row["Minute"]),
        )
    for col in ["timestamp", "datetime", "date", "time", "UnixTimestamp"]:
        if col not in row.index or pd.isna(row[col]):
            continue
        if col == "UnixTimestamp":
            return datetime.utcfromtimestamp(float(row[col]))
        ts = pd.to_datetime(row[col], utc=True, errors="coerce")
        if pd.notna(ts):
            return ts.to_pydatetime().replace(tzinfo=None)
    raise KeyError(
        "Cannot find time columns. Expected Year/Month/Day/Hour/Minute "
        "or timestamp/datetime/date/time/UnixTimestamp."
    )


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    print("Parsing timestamps...")
    df["_target_dt"] = df.apply(parse_gec_row_time, axis=1)
    if DROP_DUPLICATE_TIMESTAMPS:
        before_n = len(df)
        df = df.drop_duplicates(subset=["_target_dt"]).reset_index(drop=True)
        after_n = len(df)
        print(f"Unique timestamps: {after_n} / {before_n}")
    return df


def jsoc_range(start: datetime, end: datetime) -> str:
    return (
        f'{start.strftime("%Y.%m.%d_%H:%M:%S")}_TAI-'
        f'{end.strftime("%Y.%m.%d_%H:%M:%S")}_TAI'
    )


def final_fits_path(target_dt: datetime, wavelength: str) -> Path:
    group = wavelength_group(wavelength)
    timestamp = target_dt.strftime("%Y%m%d_%H%M")
    final_name = f"AIA{timestamp}_{wavelength.zfill(4)}_disk_256.fits"
    return OUTPUT_DIR / group / final_name


def clean_jsoc_time_selector(value: Any, fallback_dt: datetime) -> str:
    s = str(value).strip()
    if not s or s.lower() == "nan":
        return fallback_dt.strftime("%Y.%m.%d_%H:%M:%S_TAI")
    if "][" in s:
        s = s.split("][", 1)[0]
    s = s.strip("[] ")
    iso_match = re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?", s)
    if iso_match:
        return iso_match.group(0)
    jsoc_match = re.search(r"\d{4}\.\d{2}\.\d{2}_\d{2}:\d{2}:\d{2}(?:_TAI|_UTC)?", s)
    if jsoc_match:
        return jsoc_match.group(0)
    return fallback_dt.strftime("%Y.%m.%d_%H:%M:%S_TAI")


def query_metadata(
    client: drms.Client,
    target_dt: datetime,
    wavelength: str,
) -> pd.DataFrame:
    series = series_for_wavelength(wavelength)
    start = target_dt - timedelta(minutes=SEARCH_WINDOW_MINUTES)
    end = target_dt + timedelta(minutes=SEARCH_WINDOW_MINUTES)
    q = f"{series}[{jsoc_range(start, end)}][{wavelength}]"
    try:
        df = client.query(q, key=",".join(KEYS))
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        print(f"  metadata query failed for {wavelength}: {exc}")
        return pd.DataFrame(columns=KEYS)
    if df.empty:
        return df
    df = df.copy()
    df["_obs_dt"] = df["T_OBS"].apply(parse_obs_time)
    df = df[df["_obs_dt"].notna()]
    df["_diff_seconds"] = df["_obs_dt"].apply(
        lambda x: abs((x - target_dt).total_seconds())
    )
    for col in ["WAVELNTH", "QUALITY", "R_SUN", "X0_MP", "Y0_MP"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["WAVELNTH"].astype("Int64").astype(str) == str(int(wavelength))]

    if DEBUG_METADATA_PRINT:
        if df.empty:
            print(f"\n  wl={wavelength}: no metadata rows after wavelength filter")
        else:
            print(f"\n  wl={wavelength}: QUALITY values before QUALITY filter:")
            print(
                df[["T_REC", "T_OBS", "WAVELNTH", "QUALITY", "_diff_seconds"]]
                .sort_values("_diff_seconds")
                .head(10)
                .to_string(index=False)
            )

    if REQUIRE_QUALITY_ZERO:
        df = df[df["QUALITY"] == 0]
    else:
        if "QUALITY" in df.columns:
            df = df[df["QUALITY"].isna() | (df["QUALITY"] == 0)]

    df = df.dropna(subset=["R_SUN", "X0_MP", "Y0_MP"])
    df = df[df["R_SUN"] > 1000]
    df = df[df["X0_MP"].between(1500, 2600)]
    df = df[df["Y0_MP"].between(1500, 2600)]

    return df.sort_values("_diff_seconds")


def filter_metadata_for_target(df: pd.DataFrame, target_dt: datetime, wavelength: str) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    if "_obs_dt" not in df.columns:
        df["_obs_dt"] = df["T_OBS"].apply(parse_obs_time)
    df = df[df["_obs_dt"].notna()]
    if df.empty:
        return df
    if "_diff_seconds" not in df.columns:
        df["_diff_seconds"] = df["_obs_dt"].apply(
            lambda x: abs((x - target_dt).total_seconds())
        )
    for col in ["WAVELNTH", "QUALITY", "R_SUN", "X0_MP", "Y0_MP"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["WAVELNTH"].astype("Int64").astype(str) == str(int(wavelength))]
    if REQUIRE_QUALITY_ZERO:
        df = df[df["QUALITY"] == 0]
    else:
        if "QUALITY" in df.columns:
            df = df[df["QUALITY"].isna() | (df["QUALITY"] == 0)]
    df = df.dropna(subset=["R_SUN", "X0_MP", "Y0_MP"])
    df = df[df["R_SUN"] > 1000]
    df = df[df["X0_MP"].between(1500, 2600)]
    df = df[df["Y0_MP"].between(1500, 2600)]
    return df.sort_values("_diff_seconds")


def query_metadata_group(
    client: drms.Client,
    target_dt: datetime,
    group: str,
    wavelengths: list[str],
) -> Dict[str, pd.DataFrame]:
    """Query metadata once per wavelength group."""
    if not wavelengths:
        return {}
    if not BATCH_METADATA_BY_GROUP:
        return {wl: query_metadata(client, target_dt, wl) for wl in wavelengths}

    series = series_for_wavelength(wavelengths[0])
    start = target_dt - timedelta(minutes=SEARCH_WINDOW_MINUTES)
    end = target_dt + timedelta(minutes=SEARCH_WINDOW_MINUTES)
    multi_wl_selector = ",".join(str(int(wl)) for wl in wavelengths)
    q = f"{series}[{jsoc_range(start, end)}][{multi_wl_selector}]"

    try:
        df_all = client.query(q, key=",".join(KEYS))
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        if DEBUG_METADATA_PRINT:
            print(f"  batch metadata query failed for group={group}: {exc}")
        return {wl: query_metadata(client, target_dt, wl) for wl in wavelengths}

    if df_all.empty:
        return {wl: pd.DataFrame(columns=KEYS) for wl in wavelengths}

    df_all = df_all.copy()
    df_all["_obs_dt"] = df_all["T_OBS"].apply(parse_obs_time)
    df_all = df_all[df_all["_obs_dt"].notna()]
    df_all["_diff_seconds"] = df_all["_obs_dt"].apply(
        lambda x: abs((x - target_dt).total_seconds())
    )

    result: Dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for wl in wavelengths:
        df_wl = filter_metadata_for_target(df_all, target_dt, wl)
        result[wl] = df_wl
        if df_wl.empty:
            missing.append(wl)

    for wl in missing:
        result[wl] = query_metadata(client, target_dt, wl)
    return result


def record_from_metadata_df(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    if df.empty:
        return None
    rec = df.iloc[0].to_dict()
    if rec.get("_obs_dt") is None:
        parsed = parse_obs_time(rec.get("T_OBS"))
        if parsed is not None:
            rec["_obs_dt"] = parsed
    if rec.get("_obs_dt") is not None:
        rec["T_REC_CLEAN"] = clean_jsoc_time_selector(rec.get("T_REC", ""), rec["_obs_dt"])
    return rec


def make_single_record_selector(record: Dict[str, Any], wavelength: str) -> str:
    series = series_for_wavelength(wavelength)
    fallback_dt = record.get("_obs_dt")
    if fallback_dt is None:
        fallback_dt = parse_obs_time(record.get("T_OBS"))
    if fallback_dt is None:
        raise ValueError(
            f"Cannot build export query: no valid _obs_dt/T_OBS for {wavelength}"
        )
    t_rec = record.get("T_REC_CLEAN")
    if not t_rec:
        t_rec = clean_jsoc_time_selector(record.get("T_REC", ""), fallback_dt)
    return f"{series}[{t_rec}][{wavelength}]"


def make_export_query_batch(records_by_wl: Dict[str, Dict[str, Any]]) -> str:
    selectors = [make_single_record_selector(rec, wl) for wl, rec in records_by_wl.items()]
    return ",".join(selectors) + "{image}"


def finite_float(value: Any) -> Optional[float]:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(num):
        return None
    return num


def scaled_pixel_coordinate(value: float, scale: float) -> float:
    return ((float(value) - 0.5) * scale) + 0.5


def naive_datetime_seconds(dt: datetime) -> float:
    return (dt - datetime(1970, 1, 1)).total_seconds()


def batched_record_items(
    records_by_wl: Dict[str, Dict[str, Any]],
    batch_size: int,
) -> list[Dict[str, Dict[str, Any]]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    items = list(records_by_wl.items())
    return [
        dict(items[idx: idx + batch_size])
        for idx in range(0, len(items), batch_size)
    ]


def batch_geometry_is_compatible(records_by_wl: Dict[str, Dict[str, Any]]) -> bool:
    if len(records_by_wl) <= 1:
        return False

    x_values: list[float] = []
    y_values: list[float] = []
    r_values: list[float] = []
    obs_times: list[datetime] = []

    for rec in records_by_wl.values():
        x0 = finite_float(rec.get("X0_MP"))
        y0 = finite_float(rec.get("Y0_MP"))
        r_sun = finite_float(rec.get("R_SUN"))
        obs_dt = rec.get("_obs_dt")
        if x0 is None or y0 is None or r_sun is None or obs_dt is None:
            return False
        x_values.append(x0)
        y_values.append(y0)
        r_values.append(r_sun)
        obs_times.append(obs_dt)

    obs_seconds = [naive_datetime_seconds(dt) for dt in obs_times]
    shared_x0 = float(np.median(x_values))
    shared_y0 = float(np.median(y_values))
    half_size = float(max(r_values) * DISK_MARGIN)
    usable_half_size = half_size - BATCH_MIN_SPARE_PIXELS
    if usable_half_size <= 0:
        return False

    for x0, y0, r_sun in zip(x_values, y_values, r_values):
        if abs(x0 - shared_x0) + r_sun > usable_half_size:
            return False
        if abs(y0 - shared_y0) + r_sun > usable_half_size:
            return False

    return (
        max(obs_seconds) - min(obs_seconds) <= BATCH_OBS_TOLERANCE_SECONDS
    )


def make_im_patch_process_for_group(
    records_by_wl: Dict[str, Dict[str, Any]],
    target_dt: datetime,
) -> Dict[str, Any]:
    x_values: list[float] = []
    y_values: list[float] = []
    r_values: list[float] = []
    obs_times: list[datetime] = []

    for rec in records_by_wl.values():
        x0 = finite_float(rec.get("X0_MP"))
        y0 = finite_float(rec.get("Y0_MP"))
        r_sun = finite_float(rec.get("R_SUN"))
        if x0 is None or y0 is None or r_sun is None:
            raise ValueError("Cannot build batch cutout process without finite X0_MP/Y0_MP/R_SUN")
        x_values.append(x0)
        y_values.append(y0)
        r_values.append(r_sun)
        obs_dt = rec.get("_obs_dt")
        if obs_dt is not None:
            obs_times.append(obs_dt)

    x0 = float(np.median(x_values))
    y0 = float(np.median(y_values))
    r_sun = float(max(r_values))
    if obs_times:
        obs_seconds = sorted(naive_datetime_seconds(dt) for dt in obs_times)
        t_ref = datetime(1970, 1, 1) + timedelta(
            seconds=obs_seconds[len(obs_seconds) // 2]
        )
    else:
        t_ref = target_dt
    size = int(np.ceil(2 * r_sun * DISK_MARGIN))
    return {
        "im_patch": {
            "t_ref": t_ref.strftime("%Y-%m-%dT%H:%M:%S"),
            "t": 1,
            "r": 0,
            "c": 0,
            "locunits": "pixels",
            "boxunits": "pixels",
            "x": x0,
            "y": y0,
            "width": size,
            "height": size,
        }
    }


def read_full_header_from_fits(src_fits: Path) -> Tuple[np.ndarray, fits.Header]:
    with fits.open(src_fits, memmap=False) as hdul:
        primary_header = hdul[0].header.copy()
        data = None
        image_hdu_idx = 0
        for idx, hdu in enumerate(hdul):
            if hdu.data is None:
                continue
            d = np.asarray(hdu.data)
            d = np.squeeze(d)
            if d.ndim == 2 and d.size > 0:
                data = d.astype(np.float32, copy=False)
                image_hdu_idx = idx
                break
        if data is None:
            raise ValueError(f"No 2D image data found in {src_fits}")
        full_header = primary_header
        for key, value in hdul[image_hdu_idx].header.items():
            full_header[key] = value
        return data, full_header


def resize_to_256_fits(
    src_fits: Path,
    dst_fits: Path,
    record: Dict[str, Any],
    wavelength: str,
    gec_value: Any,
) -> None:
    data, original_header = read_full_header_from_fits(src_fits)

    if data.size == 0:
        raise ValueError("Empty FITS data")
    finite = np.isfinite(data)
    if finite.sum() == 0:
        raise ValueError("FITS data contains no finite pixels")
    if np.nanstd(data) == 0:
        raise ValueError("FITS data has zero variation; likely bad/empty image")

    if USE_OPENCV_RESIZE and cv2 is not None:
        small = cv2.resize(
            data,
            (FINAL_SIZE, FINAL_SIZE),
            interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32, copy=False)
    else:
        zy = FINAL_SIZE / data.shape[0]
        zx = FINAL_SIZE / data.shape[1]
        small = zoom(data, (zy, zx), order=1).astype(np.float32, copy=False)

    src_ny, src_nx = data.shape
    scale_x = FINAL_SIZE / src_nx
    scale_y = FINAL_SIZE / src_ny
    scale_mean = (scale_x + scale_y) / 2.0

    src_crpix1 = finite_float(original_header.get("CRPIX1"))
    src_crpix2 = finite_float(original_header.get("CRPIX2"))
    src_r_sun = finite_float(original_header.get("R_SUN"))
    src_record_x0 = finite_float(record.get("X0_MP"))
    src_record_y0 = finite_float(record.get("Y0_MP"))
    src_record_r_sun = finite_float(record.get("R_SUN"))

    new_crpix1 = (
        scaled_pixel_coordinate(src_crpix1, scale_x)
        if src_crpix1 is not None
        else (FINAL_SIZE + 1) / 2.0
    )
    new_crpix2 = (
        scaled_pixel_coordinate(src_crpix2, scale_y)
        if src_crpix2 is not None
        else (FINAL_SIZE + 1) / 2.0
    )
    if src_r_sun is None:
        src_r_sun = src_record_r_sun
    new_r_sun = src_r_sun * scale_mean if src_r_sun is not None else None

    remove_keys = [
        "NAXIS",
        "NAXIS1",
        "NAXIS2",
        "BITPIX",
        "EXTEND",
        "DATASUM",
        "CHECKSUM",
        "BLANK",
    ]
    for k in remove_keys:
        if k in original_header:
            del original_header[k]

    original_header["NAXIS"] = 2
    original_header["NAXIS1"] = FINAL_SIZE
    original_header["NAXIS2"] = FINAL_SIZE
    original_header["BITPIX"] = -32
    original_header["GECSRC"] = str(gec_value)
    original_header["ORIG_NX"] = int(data.shape[1])
    original_header["ORIG_NY"] = int(data.shape[0])
    original_header["FINALNX"] = FINAL_SIZE
    original_header["FINALNY"] = FINAL_SIZE
    original_header["NOTE"] = "Server cutout via JSOC im_patch; local resize to 256x256"
    original_header["CRPIX1"] = new_crpix1
    original_header["CRPIX2"] = new_crpix2
    if "CDELT1" in original_header:
        cdelt1 = finite_float(original_header.get("CDELT1"))
        if cdelt1 is not None:
            original_header["CDELT1"] = cdelt1 / scale_x
    if "CDELT2" in original_header:
        cdelt2 = finite_float(original_header.get("CDELT2"))
        if cdelt2 is not None:
            original_header["CDELT2"] = cdelt2 / scale_y
    for key in ("CD1_1", "CD2_1"):
        cd = finite_float(original_header.get(key))
        if cd is not None:
            original_header[key] = cd / scale_x
    for key in ("CD1_2", "CD2_2"):
        cd = finite_float(original_header.get(key))
        if cd is not None:
            original_header[key] = cd / scale_y
    if new_r_sun is not None:
        original_header["R_SUN"] = new_r_sun
    original_header["X0_MP"] = new_crpix1
    original_header["Y0_MP"] = new_crpix2
    if src_record_r_sun is not None:
        original_header["SRCRSUN"] = src_record_r_sun
    if src_record_x0 is not None:
        original_header["SRCX0MP"] = src_record_x0
    if src_record_y0 is not None:
        original_header["SRCY0MP"] = src_record_y0

    if record.get("T_REC"):
        original_header["T_REC"] = record.get("T_REC_CLEAN", record["T_REC"])
    if record.get("T_OBS"):
        original_header["T_OBS"] = record["T_OBS"]
    if record.get("WAVELNTH"):
        original_header["WAVELNTH"] = record["WAVELNTH"]
    quality_value = record.get("QUALITY")
    if quality_value is not None and pd.notna(quality_value):
        original_header["QUALITY"] = int(quality_value)
    else:
        original_header["QUALITY"] = -1
        original_header["QUALNOTE"] = "Original JSOC QUALITY was missing/NaN"

    dst_fits.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(data=small, header=original_header).writeto(
        dst_fits, overwrite=True, output_verify="silentfix"
    )


def downloaded_paths_from_drms(downloaded: Any, out_tmp: Path) -> list[Path]:
    if downloaded is None:
        return []

    paths: list[Path] = []

    if isinstance(downloaded, pd.DataFrame):
        if not downloaded.empty:
            for col in ("path", "filepath", "file", "local_path", "download"):
                if col in downloaded.columns:
                    for value in downloaded[col].dropna().astype(str):
                        p = Path(value)
                        if p.exists() and p.is_file():
                            paths.append(p)
            if not paths:
                for col in ("filename", "name"):
                    if col in downloaded.columns:
                        for value in downloaded[col].dropna().astype(str):
                            p = out_tmp / value
                            if p.exists() and p.is_file():
                                paths.append(p)
    elif isinstance(downloaded, (list, tuple, pd.Series, np.ndarray)):
        for value in downloaded:
            p = Path(str(value))
            if p.exists() and p.is_file():
                paths.append(p)
    else:
        p = Path(str(downloaded))
        if p.exists() and p.is_file():
            paths.append(p)

    if not paths:
        paths = [p for p in out_tmp.rglob("*.fits") if p.is_file()]

    seen = set()
    unique_paths = []
    for p in sorted(paths, key=lambda x: str(x)):
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique_paths.append(p)
    return unique_paths


def export_cutout_single(
    client: drms.Client,
    record: Dict[str, Any],
    wavelength: str,
    out_tmp: Path,
) -> Optional[Path]:
    qstr = make_single_record_selector(record, wavelength) + "{image}"
    process = {
        "im_patch": {
            "t_ref": record["_obs_dt"].strftime("%Y-%m-%dT%H:%M:%S"),
            "t": 1,
            "r": 0,
            "c": 0,
            "locunits": "pixels",
            "boxunits": "pixels",
            "x": float(record["X0_MP"]),
            "y": float(record["Y0_MP"]),
            "width": int(np.ceil(2 * float(record["R_SUN"]) * DISK_MARGIN)),
            "height": int(np.ceil(2 * float(record["R_SUN"]) * DISK_MARGIN)),
        }
    }
    shutil.rmtree(out_tmp, ignore_errors=True)
    out_tmp.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, MAX_EXPORT_RETRIES + 1):
        try:
            result = client.export(
                qstr,
                method="url",
                protocol="fits",
                email=JSOC_EMAIL,
                process=process,
            )
            result.wait(
                timeout=None,
                sleep=DRMS_WAIT_SLEEP_SECONDS,
                retries_notfound=DRMS_WAIT_RETRIES_NOTFOUND,
            )
            downloaded = result.download(
                out_tmp,
                timeout=DRMS_DOWNLOAD_TIMEOUT_SECONDS,
            )
            downloaded_files = downloaded_paths_from_drms(downloaded, out_tmp)
            if downloaded_files:
                return downloaded_files[0]
            print(f"  single export finished but no FITS found for {wavelength}")
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            print(
                f"  single export attempt {attempt}/{MAX_EXPORT_RETRIES} "
                f"failed for wl={wavelength}: {exc}"
            )
            time.sleep(2 * attempt)
    return None


def export_cutout_batch(
    client: drms.Client,
    records_by_wl: Dict[str, Dict[str, Any]],
    group: str,
    out_tmp: Path,
    target_dt: datetime,
) -> list[Path]:
    qstr = make_export_query_batch(records_by_wl)
    process = make_im_patch_process_for_group(records_by_wl, target_dt)
    shutil.rmtree(out_tmp, ignore_errors=True)
    out_tmp.mkdir(parents=True, exist_ok=True)

    try:
        result = client.export(
            qstr,
            method="url",
            protocol="fits",
            email=JSOC_EMAIL,
            process=process,
        )
        result.wait(
            timeout=None,
            sleep=DRMS_WAIT_SLEEP_SECONDS,
            retries_notfound=DRMS_WAIT_RETRIES_NOTFOUND,
        )
        downloaded = result.download(
            out_tmp,
            timeout=DRMS_DOWNLOAD_TIMEOUT_SECONDS,
        )
        downloaded_files = downloaded_paths_from_drms(downloaded, out_tmp)
        if downloaded_files:
            return downloaded_files
        print(f"  batch export finished but no FITS found for group={group}")
        print(f"  query was: {qstr}")
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        print(f"  batch export failed for group={group}: {exc}")
        print(f"  query was: {qstr}")
        print("  falling back to single-wavelength exports...")

    downloaded_single: list[Path] = []
    for wl, rec in records_by_wl.items():
        wl_tmp = out_tmp / f"single_{wl}"
        src = export_cutout_single(client, rec, wl, wl_tmp)
        if src is not None:
            downloaded_single.append(src)
    return downloaded_single


def process_row(
    row: pd.Series,
    row_idx: int,
    total_rows: int,
    log_lock: threading.Lock,
    log_entries: List[Dict[str, Any]],
    metadata_entries: List[Dict[str, Any]],
    pbar: tqdm,
) -> None:
    target_dt = row["_target_dt"]
    gec_value = row.get("igsg", "")

    client = drms.Client()

    records_by_wl_all: Dict[str, Dict[str, Any]] = {}
    missing_by_group: Dict[str, List[str]] = {}

    for group, wls in WAVELENGTHS.items():
        for wl in wls:
            final_path = final_fits_path(target_dt, wl)
            if final_path.exists():
                if LOG_EXISTING_FILES:
                    with log_lock:
                        log_entries.append({
                            "timestamp": target_dt.strftime("%Y-%m-%d %H:%M"),
                            "gec": gec_value,
                            "wavelength": wl,
                            "status": "exists",
                            "file": str(final_path),
                        })
                with log_lock:
                    pbar.update(1)
            else:
                missing_by_group.setdefault(group, []).append(wl)

    for group, missing_wls in missing_by_group.items():
        metadata_by_wl = query_metadata_group(client, target_dt, group, missing_wls)
        for wl in missing_wls:
            rec = record_from_metadata_df(metadata_by_wl.get(wl, pd.DataFrame()))
            if rec is None:
                with log_lock:
                    log_entries.append({
                        "timestamp": target_dt.strftime("%Y-%m-%d %H:%M"),
                        "gec": gec_value,
                        "wavelength": wl,
                        "status": "no_good_quality_metadata",
                        "file": "",
                    })
                    pbar.update(1)
                continue
            records_by_wl_all[wl] = rec
            with log_lock:
                metadata_entries.append({
                    "target_timestamp": target_dt.strftime("%Y-%m-%d %H:%M"),
                    "gec": gec_value,
                    "wavelength": wl,
                    "T_REC": rec.get("T_REC_CLEAN", rec.get("T_REC", "")),
                    "T_OBS": rec.get("T_OBS", ""),
                    "diff_seconds": rec.get("_diff_seconds", ""),
                    "QUALITY": rec.get("QUALITY", ""),
                    "R_SUN": rec.get("R_SUN", ""),
                    "X0_MP": rec.get("X0_MP", ""),
                    "Y0_MP": rec.get("Y0_MP", ""),
                })

    if not records_by_wl_all:
        return

    with export_semaphore:
        export_groups = []
        if BATCH_EXPORT_ALL_WAVELENGTHS:
            grouped_records = [("all", records_by_wl_all)]
        else:
            grouped_records = []
            for group, wls in WAVELENGTHS.items():
                group_records = {wl: records_by_wl_all[wl] for wl in wls if wl in records_by_wl_all}
                if group_records:
                    grouped_records.append((group, group_records))

        for group, group_records in grouped_records:
            for chunk_idx, chunk_records in enumerate(
                batched_record_items(group_records, MAX_BATCH_EXPORT_FILES)
            ):
                chunk_label = f"{group}_chunk{chunk_idx:02d}"
                tmp_subdir = (
                    TMP_DIR
                    / group
                    / target_dt.strftime("%Y%m%d_%H%M")
                    / f"chunk_{chunk_idx:02d}"
                )

                if batch_geometry_is_compatible(chunk_records):
                    downloaded_files = export_cutout_batch(
                        client=client,
                        records_by_wl=chunk_records,
                        group=chunk_label,
                        out_tmp=tmp_subdir,
                        target_dt=target_dt,
                    )
                else:
                    if len(chunk_records) > 1:
                        print(
                            f"  batch geometry mismatch for {chunk_label}; "
                            "falling back to single-wavelength exports..."
                        )
                    downloaded_files = []
                    for wl, rec in chunk_records.items():
                        wl_tmp = tmp_subdir / f"single_{wl}"
                        src = export_cutout_single(client, rec, wl, wl_tmp)
                        if src is not None:
                            downloaded_files.append(src)

                export_groups.append((chunk_label, chunk_records, downloaded_files, tmp_subdir))

        for group, records_by_wl, downloaded_files, tmp_subdir in export_groups:
            if not downloaded_files:
                for wl, rec in records_by_wl.items():
                    obs_dt = rec.get("_obs_dt")
                    obs_time = obs_dt.strftime("%Y-%m-%d %H:%M:%S") if obs_dt else ""
                    with log_lock:
                        log_entries.append({
                            "timestamp": target_dt.strftime("%Y-%m-%d %H:%M"),
                            "gec": gec_value,
                            "wavelength": wl,
                            "obs_time": obs_time,
                            "diff_seconds": rec.get("_diff_seconds", ""),
                            "quality": rec.get("QUALITY", ""),
                            "status": "export_failed",
                            "file": "",
                        })
                        pbar.update(1)
                continue

            files_by_wl: Dict[str, Path] = {}
            for src in downloaded_files:
                wl = None
                name = src.name
                for candidate in all_wavelengths():
                    if f".{candidate}." in name or f".{int(candidate)}." in name:
                        wl = candidate
                        break
                if wl is None:
                    try:
                        with fits.open(src, memmap=False) as hdul:
                            for hdu in hdul:
                                if "WAVELNTH" in hdu.header:
                                    wl = str(int(float(hdu.header["WAVELNTH"])))
                                    break
                    except Exception:
                        pass
                if wl and wl in records_by_wl:
                    files_by_wl[wl] = src
                else:
                    print(f"  cannot match wavelength for downloaded file: {src}")

            for wl, rec in records_by_wl.items():
                final_path = final_fits_path(target_dt, wl)
                if final_path.exists():
                    with log_lock:
                        log_entries.append({
                            "timestamp": target_dt.strftime("%Y-%m-%d %H:%M"),
                            "gec": gec_value,
                            "wavelength": wl,
                            "status": "exists",
                            "file": str(final_path),
                        })
                        pbar.update(1)
                    continue

                src = files_by_wl.get(wl)
                obs_dt = rec.get("_obs_dt")
                obs_time = obs_dt.strftime("%Y-%m-%d %H:%M:%S") if obs_dt else ""

                if src is None:
                    with log_lock:
                        log_entries.append({
                            "timestamp": target_dt.strftime("%Y-%m-%d %H:%M"),
                            "gec": gec_value,
                            "wavelength": wl,
                            "obs_time": obs_time,
                            "diff_seconds": rec.get("_diff_seconds", ""),
                            "quality": rec.get("QUALITY", ""),
                            "status": "downloaded_but_file_not_matched",
                            "file": "",
                        })
                        pbar.update(1)
                    continue

                try:
                    resize_to_256_fits(
                        src_fits=src,
                        dst_fits=final_path,
                        record=rec,
                        wavelength=wl,
                        gec_value=gec_value,
                    )
                    status = "downloaded_cutout_resized_256"
                    out_file = str(final_path)
                except Exception as exc:
                    print(f"  resize/save failed for {src}: {exc}")
                    status = "resize_failed"
                    out_file = str(src)

                with log_lock:
                    log_entries.append({
                        "timestamp": target_dt.strftime("%Y-%m-%d %H:%M"),
                        "gec": gec_value,
                        "wavelength": wl,
                        "obs_time": obs_time,
                        "diff_seconds": rec.get("_diff_seconds", ""),
                        "quality": rec.get("QUALITY", ""),
                        "status": status,
                        "file": out_file,
                    })
                    pbar.update(1)

            shutil.rmtree(tmp_subdir, ignore_errors=True)

    if REQUEST_SLEEP_SECONDS > 0:
        time.sleep(REQUEST_SLEEP_SECONDS)


def save_progress(log_entries: List[Dict[str, Any]], metadata_entries: List[Dict[str, Any]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log_entries).to_csv(LOG_CSV, index=False)
    pd.DataFrame(metadata_entries).to_csv(META_CSV, index=False)
    with open(META_JSON, "w", encoding="utf-8") as f:
        json.dump(metadata_entries, f, indent=2, ensure_ascii=False, default=str)


def main() -> None:
    args = parse_cli_args()
    configure_runtime(args)

    if MAX_WORKERS <= 0:
        raise RuntimeError("--max-workers must be positive")
    if MAX_CONCURRENT_EXPORTS <= 0:
        raise RuntimeError("--max-concurrent-exports must be positive")
    if MAX_BATCH_EXPORT_FILES <= 0:
        raise RuntimeError("--max-batch-export-files must be positive")
    if DRMS_DOWNLOAD_TIMEOUT_SECONDS <= 0:
        raise RuntimeError("--download-timeout must be positive")
    if not JSOC_EMAIL or "@" not in JSOC_EMAIL:
        raise RuntimeError(
            "Set a valid JSOC email with --jsoc-email or by editing JSOC_EMAIL."
        )

    print(
        "Runtime config: "
        f"input_csv={INPUT_CSV_CANDIDATES[0]}, "
        f"output_dir={OUTPUT_DIR}, "
        f"jsoc_email={JSOC_EMAIL}, "
        f"max_workers={MAX_WORKERS}, "
        f"max_concurrent_exports={MAX_CONCURRENT_EXPORTS}, "
        f"max_batch_export_files={MAX_BATCH_EXPORT_FILES}, "
        f"download_timeout={DRMS_DOWNLOAD_TIMEOUT_SECONDS}"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    df = read_gec_csv()
    print(f"Loaded {len(df)} GEC rows")
    df = prepare_dataframe(df)

    log_entries, metadata_entries = [], []
    if LOG_CSV.exists():
        try:
            log_entries = pd.read_csv(LOG_CSV).to_dict("records")
            print(f"Loaded previous log entries: {len(log_entries)}")
        except Exception as exc:
            print(f"Could not load previous log: {exc}")
    if META_CSV.exists():
        try:
            metadata_entries = pd.read_csv(META_CSV).to_dict("records")
            print(f"Loaded previous metadata entries: {len(metadata_entries)}")
        except Exception as exc:
            print(f"Could not load previous metadata: {exc}")

    total_images = len(df) * len(list(all_wavelengths()))
    pbar = tqdm(total=total_images, desc="Processing images", unit="img", position=0, leave=True)

    log_lock = threading.Lock()
    new_log_entries: List[Dict[str, Any]] = []
    new_metadata_entries: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = []
        for idx, (_, row) in enumerate(df.iterrows()):
            future = executor.submit(
                process_row,
                row,
                idx,
                len(df),
                log_lock,
                new_log_entries,
                new_metadata_entries,
                pbar,
            )
            futures.append(future)

        completed = 0
        for future in as_completed(futures):
            completed += 1
            try:
                future.result()
            except Exception as exc:
                print(f"Error processing row: {exc}")
            if completed % SAVE_EVERY_ROWS == 0:
                with log_lock:
                    all_logs = log_entries + new_log_entries
                    all_meta = metadata_entries + new_metadata_entries
                    save_progress(all_logs, all_meta)

    all_logs = log_entries + new_log_entries
    all_meta = metadata_entries + new_metadata_entries
    save_progress(all_logs, all_meta)
    pbar.close()

    log_df = pd.DataFrame(all_logs)
    print(f"\nDone. Output: {OUTPUT_DIR.resolve()}")
    if not log_df.empty and "status" in log_df.columns:
        print("Status counts:")
        print(log_df["status"].value_counts(dropna=False))
    else:
        print("No log entries were created.")


if __name__ == "__main__":
    main()

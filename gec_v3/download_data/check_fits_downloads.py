from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from astropy.io import fits

WAVELENGTHS = {
    "euv": ["94", "131", "171", "193", "211", "304", "335"],
    "uv": ["1600", "1700"],
    "vis": ["4500"],
}
FINAL_SIZE = 256


def all_wavelengths() -> list[str]:
    return WAVELENGTHS["euv"] + WAVELENGTHS["uv"] + WAVELENGTHS["vis"]


def wavelength_group(wavelength: str) -> str:
    if wavelength in WAVELENGTHS["euv"]:
        return "euv"
    if wavelength in WAVELENGTHS["uv"]:
        return "uv"
    if wavelength in WAVELENGTHS["vis"]:
        return "vis"
    raise ValueError(f"Unknown wavelength: {wavelength}")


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


def final_fits_path(output_dir: Path, target_dt: datetime, wavelength: str) -> Path:
    group = wavelength_group(wavelength)
    timestamp = target_dt.strftime("%Y%m%d_%H%M")
    final_name = f"AIA{timestamp}_{wavelength.zfill(4)}_disk_256.fits"
    return output_dir / group / final_name


def read_csv_auto(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep=None, engine="python")
    except Exception:
        return pd.read_csv(path)


def check_fits_file(path: Path, wavelength: str, strict_header_wavelength: bool) -> tuple[str, str, Optional[tuple[int, int]]]:
    if not path.exists():
        return "missing", "file does not exist", None
    if path.stat().st_size == 0:
        return "bad_empty_file", "file size is 0 bytes", None

    try:
        with fits.open(path, memmap=False) as hdul:
            data = None
            header = hdul[0].header
            for hdu in hdul:
                if hdu.data is None:
                    continue
                arr = np.squeeze(np.asarray(hdu.data))
                if arr.ndim == 2:
                    data = arr
                    header = hdu.header if hdu.header is not None else header
                    break
            if data is None:
                return "bad_no_2d_data", "no 2D image data found", None

            shape = tuple(int(x) for x in data.shape)
            if shape != (FINAL_SIZE, FINAL_SIZE):
                return "bad_shape", f"expected {(FINAL_SIZE, FINAL_SIZE)}, got {shape}", shape

            finite = np.isfinite(data)
            if finite.sum() == 0:
                return "bad_no_finite_pixels", "all pixels are NaN/Inf", shape
            if float(np.nanstd(data)) == 0.0:
                return "bad_zero_variation", "image has zero variation", shape

            header_wl = header.get("WAVELNTH", hdul[0].header.get("WAVELNTH"))
            if header_wl is not None:
                try:
                    header_wl_str = str(int(float(header_wl)))
                    if header_wl_str != str(int(wavelength)):
                        return "bad_wavelength_header", f"header WAVELNTH={header_wl}, expected {wavelength}", shape
                except Exception:
                    if strict_header_wavelength:
                        return "bad_wavelength_header", f"cannot parse WAVELNTH={header_wl!r}", shape
            elif strict_header_wavelength:
                return "bad_wavelength_header", "WAVELNTH is missing", shape

            return "ok", "", shape
    except Exception as exc:
        return "bad_open", repr(exc), None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check that all expected AIA FITS files were downloaded and are valid 256x256 FITS images."
    )
    parser.add_argument("--input-csv", default="gec_cleaned.csv", help="Input GEC CSV used by the downloader.")
    parser.add_argument("--output-dir", default="AIA_data_jsoc_cutout_256", help="Downloader output directory.")
    parser.add_argument("--report-csv", default=None, help="Where to save the detailed check report CSV.")
    parser.add_argument("--keep-duplicates", action="store_true", help="Do not drop duplicate timestamps before checking.")
    parser.add_argument(
        "--strict-header-wavelength",
        action="store_true",
        help="Treat missing/unparseable WAVELNTH header as an error.",
    )
    args = parser.parse_args()

    input_csv = Path(args.input_csv)
    output_dir = Path(args.output_dir)
    report_csv = Path(args.report_csv) if args.report_csv else output_dir / "fits_download_check_report.csv"

    df = read_csv_auto(input_csv)
    df = df.copy()
    df["_target_dt"] = df.apply(parse_gec_row_time, axis=1)

    before = len(df)
    if not args.keep_duplicates:
        df = df.drop_duplicates(subset=["_target_dt"]).reset_index(drop=True)
    after = len(df)

    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        target_dt: datetime = row["_target_dt"]
        for wl in all_wavelengths():
            path = final_fits_path(output_dir, target_dt, wl)
            status, details, shape = check_fits_file(path, wl, args.strict_header_wavelength)
            rows.append(
                {
                    "timestamp": target_dt.strftime("%Y-%m-%d %H:%M"),
                    "wavelength": wl,
                    "group": wavelength_group(wl),
                    "status": status,
                    "details": details,
                    "shape": "" if shape is None else f"{shape[0]}x{shape[1]}",
                    "file": str(path),
                }
            )

    report = pd.DataFrame(rows)
    report_csv.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(report_csv, index=False)

    expected = len(report)
    ok = int((report["status"] == "ok").sum())
    bad = expected - ok

    print("=== FITS download check ===")
    print(f"Input CSV rows: {before}")
    if not args.keep_duplicates:
        print(f"Unique timestamps checked: {after}")
    else:
        print(f"Timestamps checked, duplicates kept: {after}")
    print(f"Expected FITS files: {expected} ({after} timestamps × {len(all_wavelengths())} wavelengths)")
    print(f"OK: {ok}")
    print(f"Problems: {bad}")
    print("\nStatus counts:")
    print(report["status"].value_counts(dropna=False).to_string())
    print(f"\nDetailed report saved to: {report_csv}")

    if bad:
        problem_report = report[report["status"] != "ok"]
        problem_csv = report_csv.with_name(report_csv.stem + "_problems.csv")
        problem_report.to_csv(problem_csv, index=False)
        print(f"Problems-only report saved to: {problem_csv}")
        print("\nFirst problems:")
        cols = ["timestamp", "wavelength", "status", "details", "file"]
        print(problem_report[cols].head(30).to_string(index=False))


if __name__ == "__main__":
    main()

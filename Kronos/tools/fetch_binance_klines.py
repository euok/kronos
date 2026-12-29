"""Fetch USDs-M futures XAUUSDT klines and funding history for offline replay."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Callable, Iterable
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


SYMBOL = "XAUUSDT"
DEFAULT_BASE_URL = "https://fapi.binance.com"
FUNDING_INTERVAL_MS = 8 * 60 * 60 * 1000
FUNDING_ALLOWED_INTERVALS_MS = (4 * 60 * 60 * 1000, FUNDING_INTERVAL_MS)
FUNDING_QA_JITTER = pd.Timedelta(seconds=5)
MAX_LIMIT = 1500
INTERVAL_MILLISECONDS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}


def _utc_ms(value: int | float | str | datetime | pd.Timestamp) -> pd.Timestamp:
    if isinstance(value, (int, float)) or (
        isinstance(value, str) and value.isdigit()
    ):
        milliseconds = int(value)
        if milliseconds < 0:
            raise ValueError("Binance timestamps cannot be negative")
        return pd.Timestamp(milliseconds, unit="ms", tz="UTC")
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def normalize_klines(
    rows: Iterable[list[Any]],
    interval: str = "1m",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    interval_ms = INTERVAL_MILLISECONDS.get(interval)
    if interval_ms is None:
        raise ValueError(f"Unsupported Binance kline interval: {interval}")
    records = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) < 11:
            raise ValueError("Binance kline rows must contain at least 11 fields")
        open_time = int(row[0])
        values = np.asarray([float(row[index]) for index in range(1, 6)], dtype=float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Binance OHLCV values must be finite and positive")
        open_price, high, low, close, volume = values
        if high < max(open_price, close) or low > min(open_price, close):
            raise ValueError("Binance kline OHLC high/low must cover open and close")
        records.append({
            "timestamp": _utc_ms(open_time),
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": float(volume),
            "quote_volume": float(row[7]),
            "trades": int(row[8]),
            "taker_buy_volume": float(row[9]),
            "taker_buy_quote_volume": float(row[10]),
        })
    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        raise ValueError("No XAUUSDT klines were returned")
    frame = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    duplicate_count = int(frame["timestamp"].duplicated(keep="first").sum())
    frame = frame.drop_duplicates("timestamp", keep="first").reset_index(drop=True)
    deltas = frame["timestamp"].diff().dropna()
    if not deltas.empty and deltas.iloc[0].total_seconds() <= 0:
        raise ValueError("Kline timestamps must be strictly increasing")

    qa = _qa_frame(
        frame,
        "timestamp",
        "kline",
        expected_interval=pd.Timedelta(milliseconds=interval_ms),
    )
    qa["duplicate_count"] = duplicate_count
    qa["instrument"] = SYMBOL
    qa["interval"] = interval
    qa["timestamp_convention"] = "bar_start"
    qa["timestamp_timezone"] = "UTC"
    qa["open_time_unit"] = "milliseconds"
    return frame, qa


def normalize_funding(rows: Iterable[dict[str, Any] | list[Any]]) -> tuple[pd.DataFrame, dict[str, Any]]:
    records = []
    for row in rows:
        if isinstance(row, dict):
            funding_time = row["fundingTime"]
            funding_rate = row["fundingRate"]
            mark_price = row.get("markPrice")
        elif isinstance(row, (list, tuple)) and len(row) >= 2:
            funding_time = row[0]
            funding_rate = row[1]
            mark_price = row[2] if len(row) > 2 else None
        else:
            raise ValueError("Funding rows must contain fundingTime and fundingRate")
        timestamp = _utc_ms(funding_time)
        rate = float(funding_rate)
        if not np.isfinite(rate):
            raise ValueError("Funding rates must be finite")
        records.append({
            "timestamp": timestamp,
            "funding_rate": rate,
            "mark_price": None if mark_price is None else float(mark_price),
        })
    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        raise ValueError("No XAUUSDT funding rows were returned")
    frame = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    duplicate_count = int(frame["timestamp"].duplicated(keep="first").sum())
    frame = frame.drop_duplicates("timestamp", keep="first").reset_index(drop=True)
    qa = _qa_frame(frame, "timestamp", "funding")
    qa["duplicate_count"] = duplicate_count
    qa["instrument"] = SYMBOL
    qa["timestamp_convention"] = "funding_settlement"
    qa["timestamp_timezone"] = "UTC"
    qa["schedule"] = "4h or 8h UTC funding cadence"

    funding_deltas = frame["timestamp"].diff().dropna()
    funding_gaps = [
        (index, delta)
        for index, delta in enumerate(funding_deltas, start=1)
        if not any(
            abs(delta - pd.Timedelta(milliseconds=interval_ms)) <= FUNDING_QA_JITTER
            for interval_ms in FUNDING_ALLOWED_INTERVALS_MS
        )
    ]
    qa["gap_count"] = len(funding_gaps)
    qa["gaps"] = [
        {
            "from": frame["timestamp"].iloc[index - 1].isoformat(),
            "to": frame["timestamp"].iloc[index].isoformat(),
            "observed_seconds": float(delta.total_seconds()),
        }
        for index, delta in funding_gaps
    ][:100]
    qa["funding_cadence_tolerance_seconds"] = FUNDING_QA_JITTER.total_seconds()
    rates = frame["funding_rate"].to_numpy(dtype=float)
    if rates.size:
        median = float(np.median(rates))
        mad = float(np.median(np.abs(rates - median)))
        robust_scale = 1.4826 * mad
        outliers = (
            np.abs(rates - median) / robust_scale > 10
            if robust_scale > 0
            else np.abs(rates - median) > 0.01
        )
        qa["outlier_count"] = int(outliers.sum())
        qa["outlier_row_indices"] = np.flatnonzero(outliers).tolist()[:100]
    return frame, qa


def _qa_frame(
    frame: pd.DataFrame,
    timestamp_column: str,
    kind: str,
    *,
    expected_interval: pd.Timedelta | None = None,
) -> dict[str, Any]:
    timestamps = frame[timestamp_column]
    if timestamps.duplicated().any():
        raise ValueError(f"{kind} timestamps must be unique after deduplication")
    if not timestamps.is_monotonic_increasing:
        raise ValueError(f"{kind} timestamps must be monotonic")
    deltas = timestamps.diff().dropna()
    gaps = []
    if kind == "kline":
        if expected_interval is None:
            raise ValueError("Kline QA requires an expected bar interval")
        for index, delta in enumerate(deltas, start=1):
            if delta > expected_interval:
                gaps.append(
                    {
                        "from": frame[timestamp_column].iloc[index - 1].isoformat(),
                        "to": frame[timestamp_column].iloc[index].isoformat(),
                        "observed_seconds": float(delta.total_seconds()),
                    }
                )
    gap_count = len(gaps)
    values = frame["close"].to_numpy(dtype=float) if kind == "kline" else frame["funding_rate"].to_numpy(dtype=float)
    if kind == "kline":
        log_returns = np.diff(np.log(values))
        median = float(np.median(log_returns)) if log_returns.size else 0.0
        mad = float(np.median(np.abs(log_returns - median))) if log_returns.size else 0.0
    else:
        median = float(np.median(values)) if values.size else 0.0
        mad = float(np.median(np.abs(values - median))) if values.size else 0.0
    robust_scale = 1.4826 * mad
    if kind == "kline":
        outliers = (
            np.abs(log_returns - median) / robust_scale > 10
            if robust_scale > 0 and log_returns.size
            else np.abs(log_returns - median) > 0.05
        )
        outlier_indices = (np.flatnonzero(outliers) + 1).tolist() if log_returns.size else []
    else:
        outliers = (
            np.abs(values - median) / robust_scale > 10
            if robust_scale > 0 and values.size
            else np.abs(values - median) > 0.01
        )
        outlier_indices = np.flatnonzero(outliers).tolist() if values.size else []
    return {
        "row_count": len(frame),
        "gap_count": gap_count,
        "gaps": gaps[:100],
        "outlier_count": len(outlier_indices),
        "outlier_row_indices": outlier_indices[:100],
        "first_timestamp_utc": timestamps.iloc[0].isoformat(),
        "last_timestamp_utc": timestamps.iloc[-1].isoformat(),
    }


def _http_json(
    base_url: str,
    endpoint: str,
    params: dict[str, Any],
    opener: Callable[..., Any] = urlopen,
) -> list[Any] | dict[str, Any]:
    url = f"{base_url.rstrip('/')}{endpoint}?{urlencode(params)}"
    request = Request(url, headers={"Accept": "application/json"})
    with opener(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_klines_chunked(
    *,
    start_ms: int,
    end_ms: int,
    interval: str,
    base_url: str = DEFAULT_BASE_URL,
    opener: Callable[..., Any] = urlopen,
) -> tuple[list[list[Any]], int]:
    if end_ms <= start_ms:
        raise ValueError("endTime must be greater than startTime")
    cursor = start_ms
    rows: list[list[Any]] = []
    requests = 0
    while cursor < end_ms:
        payload = _http_json(
            base_url,
            "/fapi/v1/klines",
            {
                "symbol": SYMBOL,
                "interval": interval,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": MAX_LIMIT,
            },
            opener,
        )
        requests += 1
        if not isinstance(payload, list):
            raise RuntimeError(f"Unexpected Binance kline response: {payload!r}")
        if not payload:
            break
        for row in payload:
            open_time = int(row[0])
            if open_time >= cursor:
                rows.append(row)
        last_open = int(payload[-1][0])
        interval_ms = INTERVAL_MILLISECONDS.get(interval)
        if interval_ms is None:
            raise ValueError(f"Unsupported Binance kline interval: {interval}")
        next_cursor = last_open + interval_ms
        if last_open < cursor:
            break
        if next_cursor <= cursor:
            raise RuntimeError("Binance pagination did not advance")
        cursor = next_cursor
    return rows, requests


def fetch_funding_chunked(
    *,
    start_ms: int,
    end_ms: int,
    base_url: str = DEFAULT_BASE_URL,
    opener: Callable[..., Any] = urlopen,
) -> tuple[list[dict[str, Any]], int]:
    if end_ms <= start_ms:
        raise ValueError("endTime must be greater than startTime")
    cursor = start_ms
    rows: list[dict[str, Any]] = []
    requests = 0
    while cursor < end_ms:
        payload = _http_json(
            base_url,
            "/fapi/v1/fundingRate",
            {
                "symbol": SYMBOL,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": 1000,
            },
            opener,
        )
        requests += 1
        if not isinstance(payload, list):
            raise RuntimeError(f"Unexpected Binance funding response: {payload!r}")
        if not payload:
            break
        for row in payload:
            if int(row["fundingTime"]) >= cursor:
                rows.append(row)
        last_time = int(payload[-1]["fundingTime"])
        next_cursor = last_time + FUNDING_INTERVAL_MS
        if last_time < cursor:
            break
        if next_cursor <= cursor:
            raise RuntimeError("Binance funding pagination did not advance")
        cursor = next_cursor
    return rows, requests


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_datasets(
    klines: pd.DataFrame,
    kline_qa: dict[str, Any],
    funding: pd.DataFrame,
    funding_qa: dict[str, Any],
    *,
    output_dir: Path,
    interval: str,
    source: str,
    kline_requests: int,
    funding_requests: int,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    kline_path = output_dir / f"{SYMBOL}_{interval}_klines.parquet"
    funding_path = output_dir / f"{SYMBOL}_funding.parquet"
    kline_qa_path = output_dir / f"{SYMBOL}_{interval}_klines.qa.json"
    funding_qa_path = output_dir / f"{SYMBOL}_funding.qa.json"
    kline_manifest_path = output_dir / f"{SYMBOL}_{interval}_klines.manifest.json"
    funding_manifest_path = output_dir / f"{SYMBOL}_funding.manifest.json"
    klines.to_parquet(kline_path, index=False, compression="zstd")
    funding.to_parquet(funding_path, index=False, compression="zstd")
    _write_json(kline_qa_path, kline_qa)
    _write_json(funding_qa_path, funding_qa)
    kline_manifest = {
        "instrument": SYMBOL,
        "venue": "Binance USDs-M Futures",
        "endpoint": "/fapi/v1/klines",
        "interval": interval,
        "timestamp_convention": "openTime_ms_start",
        "timestamp_timezone": "UTC",
        "source": source,
        "request_count": kline_requests,
        "data_file": kline_path.name,
        "data_sha256": _sha256_file(kline_path),
        "qa_file": kline_qa_path.name,
        "qa_sha256": _sha256_file(kline_qa_path),
        "row_count": len(klines),
        "first_timestamp_utc": kline_qa["first_timestamp_utc"],
        "last_timestamp_utc": kline_qa["last_timestamp_utc"],
    }
    funding_manifest = {
        "instrument": SYMBOL,
        "venue": "Binance USDs-M Futures",
        "endpoint": "/fapi/v1/fundingRate",
        "schedule": "00:00, 08:00, 16:00 UTC",
        "timestamp_timezone": "UTC",
        "source": source,
        "request_count": funding_requests,
        "data_file": funding_path.name,
        "data_sha256": _sha256_file(funding_path),
        "qa_file": funding_qa_path.name,
        "qa_sha256": _sha256_file(funding_qa_path),
        "row_count": len(funding),
        "first_timestamp_utc": funding_qa["first_timestamp_utc"],
        "last_timestamp_utc": funding_qa["last_timestamp_utc"],
    }
    _write_json(kline_manifest_path, kline_manifest)
    _write_json(funding_manifest_path, funding_manifest)
    return {
        "kline_manifest": kline_manifest,
        "funding_manifest": funding_manifest,
    }


def _read_fixture(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Fixture JSON must be an object")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data") / "binance")
    parser.add_argument("--interval", default="1m")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="Binance futures base URL (testnet/demo or production REST host)",
    )
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args(argv)
    end_ms = int(args.end) if args.end and args.end.isdigit() else (
        int(_utc_ms(args.end).timestamp() * 1000)
        if args.end
        else int(datetime.now(timezone.utc).timestamp() * 1000)
    )
    start_ms = int(args.start) if args.start and args.start.isdigit() else (
        int(_utc_ms(args.start).timestamp() * 1000)
        if args.start
        else end_ms - 24 * 30 * 86_400_000
    )
    if args.fixture:
        fixture = _read_fixture(args.fixture)
        kline_rows = fixture.get("klines", [])
        funding_rows = fixture.get("fundingRate", fixture.get("funding", []))
        kline_requests = 0
        funding_requests = 0
        source = f"fixture:{args.fixture.name}"
    else:
        kline_rows, kline_requests = fetch_klines_chunked(
            start_ms=start_ms,
            end_ms=end_ms,
            interval=args.interval,
            base_url=args.base_url,
        )
        funding_rows, funding_requests = fetch_funding_chunked(
            start_ms=start_ms,
            end_ms=end_ms,
            base_url=args.base_url,
        )
        source = f"binance_futures_api:{args.base_url}"
    kline_frame, kline_qa = normalize_klines(kline_rows, interval=args.interval)
    funding_frame, funding_qa = normalize_funding(funding_rows)
    manifests = write_datasets(
        kline_frame,
        kline_qa,
        funding_frame,
        funding_qa,
        output_dir=args.output_dir,
        interval=args.interval,
        source=source,
        kline_requests=kline_requests,
        funding_requests=funding_requests,
    )
    print(
        f"{SYMBOL}: klines={len(kline_frame)} funding={len(funding_frame)} "
        f"kline_gaps={kline_qa['gap_count']} funding_gaps={funding_qa['gap_count']} "
        f"klines_sha256={manifests['kline_manifest']['data_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

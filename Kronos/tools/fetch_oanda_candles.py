"""Fetch and quality-check OANDA bid/ask candles without placing orders."""

from __future__ import annotations

import argparse
import calendar
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


GRANULARITY = {"M1": pd.Timedelta(minutes=1), "M5": pd.Timedelta(minutes=5)}
BASE_URL = "https://api-fxpractice.oanda.com/v3"
MAX_CANDLES_PER_REQUEST = 5000


def _utc(value: str | datetime | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _candle_frame(payloads: Iterable[dict[str, Any]], granularity: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    if granularity not in GRANULARITY:
        raise ValueError(f"Unsupported granularity: {granularity}")
    records: list[dict[str, Any]] = []
    for payload in payloads:
        if not isinstance(payload, dict) or not isinstance(payload.get("candles"), list):
            raise ValueError("OANDA fixture/response must contain a candles list")
        for candle in payload["candles"]:
            if not candle.get("complete", True):
                continue
            timestamp = _utc(candle["time"])
            bid = candle.get("bid")
            ask = candle.get("ask")
            if not isinstance(bid, dict) or not isinstance(ask, dict):
                raise ValueError("BA candles must contain bid and ask OHLC objects")
            row: dict[str, Any] = {
                "timestamp_utc": timestamp,
                "timestamp_new_york": timestamp.tz_convert("America/New_York"),
                "volume": int(candle["volume"]),
            }
            for field in ("o", "h", "l", "c"):
                bid_value = float(bid[field])
                ask_value = float(ask[field])
                if not np.isfinite([bid_value, ask_value]).all():
                    raise ValueError("OANDA bid/ask candle values must be finite")
                if bid_value <= 0 or ask_value < bid_value:
                    raise ValueError("OANDA bid/ask prices are invalid")
                name = {"o": "open", "h": "high", "l": "low", "c": "close"}[field]
                row[f"bid_{name}"] = bid_value
                row[f"ask_{name}"] = ask_value
                row[f"mid_{name}"] = (bid_value + ask_value) / 2
            for quote_side in ("bid", "ask"):
                if row[f"{quote_side}_high"] < max(
                    row[f"{quote_side}_open"],
                    row[f"{quote_side}_close"],
                ):
                    raise ValueError(
                        f"OANDA {quote_side} candle high must cover open and close"
                    )
                if row[f"{quote_side}_low"] > min(
                    row[f"{quote_side}_open"],
                    row[f"{quote_side}_close"],
                ):
                    raise ValueError(
                        f"OANDA {quote_side} candle low must cover open and close"
                    )
            if row["volume"] < 0:
                raise ValueError("OANDA candle volume cannot be negative")
            records.append(row)

    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        raise ValueError("No complete BA candles were returned")
    frame = frame.sort_values("timestamp_utc", kind="stable").reset_index(drop=True)
    duplicate_count = int(frame["timestamp_utc"].duplicated(keep="first").sum())
    frame = frame.drop_duplicates("timestamp_utc", keep="first").reset_index(drop=True)
    deltas = frame["timestamp_utc"].diff().dropna()
    expected = GRANULARITY[granularity]
    gap_rows = [
        {
            "from": (row.timestamp_utc - delta).isoformat(),
            "to": row.timestamp_utc.isoformat(),
            "observed_seconds": float(delta.total_seconds()),
        }
        for row, delta in zip(frame.iloc[1:].itertuples(), deltas)
        if delta > expected * 1.5
    ]
    log_returns = np.log(frame["mid_close"]).diff().dropna().to_numpy(dtype=float)
    if log_returns.size:
        median = float(np.median(log_returns))
        mad = float(np.median(np.abs(log_returns - median)))
        robust_scale = 1.4826 * mad
        if robust_scale > 0:
            outlier_mask = (
                (np.abs(log_returns - median) / robust_scale > 10)
                | (np.abs(log_returns - median) > 0.05)
            )
        else:
            outlier_mask = np.abs(log_returns - median) > 0.05
        outlier_indices = (np.flatnonzero(outlier_mask) + 1).tolist()
    else:
        outlier_indices = []
    qa = {
        "row_count": len(frame),
        "duplicate_count": duplicate_count,
        "gap_count": len(gap_rows),
        "gaps": gap_rows[:100],
        "outlier_count": len(outlier_indices),
        "outlier_row_indices": outlier_indices[:100],
        "timestamp_order": "strictly_increasing_after_deduplication",
        "timestamp_convention": "start",
        "timezone_storage": "UTC",
        "timezone_view": "America/New_York",
        "first_timestamp_utc": frame["timestamp_utc"].iloc[0].isoformat(),
        "last_timestamp_utc": frame["timestamp_utc"].iloc[-1].isoformat(),
    }
    return frame, qa


def _fetch_page(
    *,
    token: str,
    granularity: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    base_url: str,
    opener: Callable[..., Any] = urlopen,
) -> dict[str, Any]:
    query = urlencode({
        "price": "BA",
        "granularity": granularity,
        "from": start.isoformat().replace("+00:00", "Z"),
        "to": end.isoformat().replace("+00:00", "Z"),
        "count": MAX_CANDLES_PER_REQUEST,
    })
    request = Request(
        f"{base_url.rstrip('/')}/instruments/XAU_USD/candles?{query}",
        headers={"Authorization": f"Bearer {token}", "Accept-Datetime-Format": "RFC3339"},
    )
    try:
        with opener(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError) as error:
        raise RuntimeError(f"OANDA candle request failed: {error}") from error


def fetch_oanda_candles(
    *,
    token: str,
    granularity: str,
    start: str | datetime | pd.Timestamp,
    end: str | datetime | pd.Timestamp,
    base_url: str = BASE_URL,
    opener: Callable[..., Any] = urlopen,
) -> tuple[list[dict[str, Any]], int]:
    """Fetch a bounded range in OANDA's 5,000-candle API pages."""
    start_utc, end_utc = _utc(start), _utc(end)
    if granularity not in GRANULARITY:
        raise ValueError(f"Unsupported granularity: {granularity}")
    if not token:
        raise ValueError("OANDA practice token is required")
    if end_utc <= start_utc:
        raise ValueError("end must be later than start")
    pages: list[dict[str, Any]] = []
    cursor = start_utc
    request_count = 0
    while cursor < end_utc:
        page = _fetch_page(
            token=token,
            granularity=granularity,
            start=cursor,
            end=end_utc,
            base_url=base_url,
            opener=opener,
        )
        request_count += 1
        candles = page.get("candles", [])
        if not candles:
            break
        pages.append(page)
        last_timestamp = _utc(candles[-1]["time"])
        next_cursor = last_timestamp + GRANULARITY[granularity]
        if next_cursor <= cursor:
            raise RuntimeError("OANDA pagination did not advance")
        cursor = next_cursor
    return pages, request_count


def _fixture_payloads(path: Path, granularity: str) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and granularity in payload:
        payload = payload[granularity]
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        return [payload]
    raise ValueError("Fixture JSON must be an OANDA payload or payload list")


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


def write_dataset(
    frame: pd.DataFrame,
    qa: dict[str, Any],
    *,
    output_dir: Path,
    granularity: str,
    source: str,
    request_count: int,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / f"XAU_USD_{granularity}_BA.parquet"
    qa_path = output_dir / f"XAU_USD_{granularity}_BA.qa.json"
    manifest_path = output_dir / f"XAU_USD_{granularity}_BA.manifest.json"
    frame.to_parquet(parquet_path, index=False, compression="zstd")
    _write_json(qa_path, qa)
    manifest = {
        "instrument": "XAU/USD",
        "granularity": granularity,
        "price_components": "BA",
        "timestamp_convention": "bar_start",
        "timestamp_storage_timezone": "UTC",
        "timestamp_local_timezone": "America/New_York",
        "source": source,
        "request_count": request_count,
        "data_file": parquet_path.name,
        "data_sha256": _sha256_file(parquet_path),
        "qa_file": qa_path.name,
        "qa_sha256": _sha256_file(qa_path),
        "row_count": len(frame),
        "first_timestamp_utc": qa["first_timestamp_utc"],
        "last_timestamp_utc": qa["last_timestamp_utc"],
    }
    _write_json(manifest_path, manifest)
    return manifest


def _months_ago(value: datetime, months: int) -> datetime:
    year = value.year
    month = value.month - months
    while month <= 0:
        year -= 1
        month += 12
    day = min(value.day, calendar.monthrange(year, month)[1])
    return value.replace(year=year, month=month, day=day)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data") / "oanda")
    parser.add_argument("--months", type=int, default=24)
    parser.add_argument("--start", default=None, help="UTC ISO timestamp override")
    parser.add_argument("--end", default=None, help="UTC ISO timestamp override")
    parser.add_argument("--granularity", choices=tuple(GRANULARITY), action="append")
    parser.add_argument("--fixture", type=Path, help="Offline OANDA response JSON fixture")
    parser.add_argument(
        "--token-env",
        default="OANDA_PRACTICE_TOKEN",
        help="Environment variable holding the OANDA practice token",
    )
    args = parser.parse_args(argv)
    if args.months < 24 and args.start is None:
        parser.error("--months must be at least 24")
    end = _utc(args.end or datetime.now(timezone.utc))
    start = _utc(args.start) if args.start else _utc(_months_ago(end.to_pydatetime(), args.months))
    granularities = args.granularity or list(GRANULARITY)
    token = os.environ.get(args.token_env)
    if args.fixture is None and not token:
        parser.error(f"{args.token_env} is required unless --fixture is provided")
    for granularity in granularities:
        if args.fixture is not None:
            payloads = _fixture_payloads(args.fixture, granularity)
            source = f"fixture:{args.fixture.name}"
            request_count = 0
        else:
            try:
                payloads, request_count = fetch_oanda_candles(
                    token=token or "",
                    granularity=granularity,
                    start=start,
                    end=end,
                )
            except RuntimeError as error:
                print(str(error), file=sys.stderr)
                return 1
            source = "oanda_practice_api"
        frame, qa = _candle_frame(payloads, granularity)
        manifest = write_dataset(
            frame,
            qa,
            output_dir=args.output_dir,
            granularity=granularity,
            source=source,
            request_count=request_count,
        )
        print(
            f"{granularity}: {manifest['row_count']} bars; "
            f"gaps={qa['gap_count']} duplicates={qa['duplicate_count']} "
            f"outliers={qa['outlier_count']}; sha256={manifest['data_sha256']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

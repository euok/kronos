"""Run a read-only connectivity check against Binance USDⓈ-M Demo."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
from collections.abc import Callable, Mapping
from pathlib import Path
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.binance_demo_config import (  # noqa: E402
    BinanceDemoConfig,
    load_demo_config,
)


class BinanceDemoRequestError(RuntimeError):
    """Sanitized error for Binance Demo request failures."""


JsonRequester = Callable[[str, Mapping[str, str]], Any]
PERPETUAL_CONTRACT_TYPES = {"PERPETUAL", "TRADIFI_PERPETUAL"}


def _request_json(url: str, headers: Mapping[str, str]) -> Any:
    request = Request(url, headers=dict(headers), method="GET")
    try:
        with urlopen(request, timeout=15) as response:
            raw = response.read()
    except HTTPError as exc:
        raise BinanceDemoRequestError(
            f"Binance Demo API request failed (HTTP {exc.code})"
        ) from None
    except (URLError, OSError):
        raise BinanceDemoRequestError(
            "Binance Demo API request failed (network error)"
        ) from None
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise BinanceDemoRequestError(
            "Binance Demo API returned an invalid JSON response"
        ) from None


def parse_symbol_metadata(payload: Any, symbol: str) -> dict[str, str]:
    if not isinstance(payload, Mapping) or not isinstance(payload.get("symbols"), list):
        raise BinanceDemoRequestError("Binance exchange-info response has an invalid shape")
    for item in payload["symbols"]:
        if isinstance(item, Mapping) and item.get("symbol") == symbol:
            metadata = {
                name: str(item.get(name, ""))
                for name in ("symbol", "status", "contractType", "baseAsset", "quoteAsset")
            }
            if metadata["contractType"] not in PERPETUAL_CONTRACT_TYPES:
                raise BinanceDemoRequestError(
                    f"Configured symbol {symbol} is not a perpetual contract"
                )
            if metadata["status"] != "TRADING":
                raise BinanceDemoRequestError(
                    f"Configured symbol {symbol} is not currently trading"
                )
            return metadata
    raise BinanceDemoRequestError(
        f"Configured symbol {symbol} was not found in Binance exchange info"
    )


def check_demo_connectivity(
    config: BinanceDemoConfig,
    *,
    requester: JsonRequester = _request_json,
    timestamp_ms: int | None = None,
) -> dict[str, Any]:
    base_url = config.base_url.rstrip("/")
    exchange_info = requester(
        f"{base_url}/fapi/v1/exchangeInfo",
        {"Accept": "application/json"},
    )
    metadata = parse_symbol_metadata(exchange_info, config.symbol)

    params = {"recvWindow": "5000"}
    if timestamp_ms is not None:
        params["timestamp"] = str(timestamp_ms)
    else:
        from time import time

        params["timestamp"] = str(int(time() * 1000))
    query = urlencode(params)
    signature = hmac.new(
        config.api_secret.encode("utf-8"),
        query.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    balance_url = (
        f"{base_url}/fapi/v3/balance?{query}&signature={signature}"
    )
    balances = requester(
        balance_url,
        {
            "Accept": "application/json",
            "X-MBX-APIKEY": config.api_key,
        },
    )
    if not isinstance(balances, list) or any(
        not isinstance(item, Mapping) or not isinstance(item.get("asset"), str)
        for item in balances
    ):
        raise BinanceDemoRequestError("Binance balance response has an invalid shape")

    return {
        "symbol": metadata,
        "balance_records": len(balances),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate local configuration without making network requests",
    )
    args = parser.parse_args(argv)
    try:
        config = load_demo_config(require_credentials=not args.dry_run)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(
            f"Dry run passed: {config.symbol} configured for Binance Demo; "
            "network disabled and no orders submitted."
        )
        return 0

    try:
        result = check_demo_connectivity(config)
    except BinanceDemoRequestError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    symbol = result["symbol"]
    print(
        f"Read-only Binance Demo check passed: {symbol['symbol']} "
        f"{symbol['contractType']} {symbol['status']}; "
        f"balance endpoint reachable ({result['balance_records']} asset records). "
        "No orders submitted."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

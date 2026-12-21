"""Local configuration for read-only Binance USDⓈ-M Demo checks."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from typing import Mapping
from urllib.parse import urlsplit

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


DEFAULT_DEMO_BASE_URL = "https://demo-fapi.binance.com"
DEFAULT_SYMBOL = "XAUUSDT"
_PROJECT_ENV = Path(__file__).resolve().parents[1] / ".env"
_SYMBOL_PATTERN = re.compile(r"^[A-Z0-9]{5,20}$")
_PLACEHOLDERS = {
    "your_demo_api_key_here",
    "your_demo_api_secret_here",
}


def redact_secret(value: str | None) -> str:
    return "[REDACTED]" if value else "[unset]"


@dataclass(frozen=True)
class BinanceDemoConfig:
    api_key: str = field(repr=False)
    api_secret: str = field(repr=False)
    base_url: str = DEFAULT_DEMO_BASE_URL
    symbol: str = DEFAULT_SYMBOL

    def __repr__(self) -> str:
        return (
            "BinanceDemoConfig("
            f"api_key={redact_secret(self.api_key)!r}, "
            f"api_secret={redact_secret(self.api_secret)!r}, "
            f"base_url={self.base_url!r}, symbol={self.symbol!r})"
        )


def load_demo_config(
    environ: Mapping[str, str] | None = None,
    *,
    require_credentials: bool = True,
) -> BinanceDemoConfig:
    if environ is None:
        if load_dotenv is not None:
            load_dotenv(dotenv_path=_PROJECT_ENV, override=False)
        values: Mapping[str, str] = os.environ
    else:
        values = environ

    api_key = values.get("BINANCE_TESTNET_API_KEY", "").strip()
    api_secret = values.get("BINANCE_TESTNET_API_SECRET", "").strip()
    missing = [
        name
        for name, value in (
            ("BINANCE_TESTNET_API_KEY", api_key),
            ("BINANCE_TESTNET_API_SECRET", api_secret),
        )
        if not value or value.lower() in _PLACEHOLDERS
    ]
    if require_credentials and missing:
        raise ValueError(
            "Missing required Binance Demo credential environment variable(s): "
            + ", ".join(missing)
        )
    if any(ord(char) < 32 or ord(char) == 127 for char in api_key + api_secret):
        raise ValueError("Binance Demo credentials contain unsupported control characters")

    base_url = values.get("BINANCE_DEMO_BASE_URL", DEFAULT_DEMO_BASE_URL).strip()
    symbol = values.get("BINANCE_SYMBOL", DEFAULT_SYMBOL).strip().upper()
    parsed_url = urlsplit(base_url)
    if (
        parsed_url.scheme != "https"
        or parsed_url.hostname != "demo-fapi.binance.com"
        or parsed_url.username is not None
        or parsed_url.password is not None
        or parsed_url.path not in ("", "/")
        or parsed_url.query
        or parsed_url.fragment
    ):
        raise ValueError(
            "BINANCE_DEMO_BASE_URL must use the HTTPS Binance Demo Futures endpoint"
        )
    if not _SYMBOL_PATTERN.fullmatch(symbol):
        raise ValueError("BINANCE_SYMBOL must be a valid uppercase futures symbol")

    return BinanceDemoConfig(
        api_key=api_key,
        api_secret=api_secret,
        base_url=DEFAULT_DEMO_BASE_URL,
        symbol=symbol,
    )

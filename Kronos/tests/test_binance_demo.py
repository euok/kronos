from __future__ import annotations

import hashlib
import hmac
from urllib.parse import parse_qs, urlsplit
from urllib.error import URLError

import pytest

from services.binance_demo_config import BinanceDemoConfig, load_demo_config
from tools.check_binance_demo import (
    BinanceDemoRequestError,
    _request_json,
    check_demo_connectivity,
)


def test_demo_config_requires_both_credentials_without_echoing_values() -> None:
    with pytest.raises(ValueError) as exc_info:
        load_demo_config(
            {
                "BINANCE_TESTNET_API_KEY": "",
                "BINANCE_TESTNET_API_SECRET": "not-a-real-secret",
            }
        )

    assert "BINANCE_TESTNET_API_KEY" in str(exc_info.value)
    assert "not-a-real-secret" not in str(exc_info.value)


def test_demo_config_repr_redacts_credentials() -> None:
    api_key = "demo-key-value"
    api_secret = "demo-secret-value"
    config = load_demo_config(
        {
            "BINANCE_TESTNET_API_KEY": api_key,
            "BINANCE_TESTNET_API_SECRET": api_secret,
        }
    )

    assert api_key not in repr(config)
    assert api_secret not in repr(config)
    assert "[REDACTED]" in repr(config)


@pytest.mark.parametrize("contract_type", ["PERPETUAL", "TRADIFI_PERPETUAL"])
def test_demo_check_parses_xauusdt_and_signs_balance_request(contract_type) -> None:
    api_key = "demo-key"
    api_secret = "demo-secret"
    config = BinanceDemoConfig(
        api_key=api_key,
        api_secret=api_secret,
    )
    calls = []

    def requester(url, headers):
        calls.append((url, headers))
        if urlsplit(url).path == "/fapi/v1/exchangeInfo":
            return {
                "symbols": [
                    {
                        "symbol": "XAUUSDT",
                        "status": "TRADING",
                        "contractType": contract_type,
                        "underlyingType": "COMMODITY",
                        "baseAsset": "XAU",
                        "quoteAsset": "USDT",
                    }
                ]
            }
        return [
            {"asset": "USDT", "balance": "1234.56", "availableBalance": "1200.00"}
        ]

    result = check_demo_connectivity(
        config,
        requester=requester,
        timestamp_ms=1_800_000_000_000,
    )

    assert result["symbol"] == {
        "symbol": "XAUUSDT",
        "status": "TRADING",
        "contractType": contract_type,
        "baseAsset": "XAU",
        "quoteAsset": "USDT",
    }
    assert result["balance_records"] == 1
    assert len(calls) == 2
    balance_url, headers = calls[1]
    query = parse_qs(urlsplit(balance_url).query)
    signed_payload = "recvWindow=5000&timestamp=1800000000000"
    expected_signature = hmac.new(
        api_secret.encode(),
        signed_payload.encode(),
        hashlib.sha256,
    ).hexdigest()
    assert query["signature"] == [expected_signature]
    assert headers["X-MBX-APIKEY"] == api_key
    assert "1234.56" not in repr(result)


def test_demo_check_rejects_non_perpetual_metadata() -> None:
    config = BinanceDemoConfig(api_key="demo-key", api_secret="demo-secret")

    with pytest.raises(BinanceDemoRequestError, match="not a perpetual"):
        check_demo_connectivity(
            config,
            requester=lambda _url, _headers: {
                "symbols": [
                    {
                        "symbol": "XAUUSDT",
                        "status": "TRADING",
                        "contractType": "CURRENT_QUARTER",
                    }
                ]
            },
        )


def test_network_errors_are_sanitized(monkeypatch) -> None:
    secret = "never-echo-this-secret"

    def fail_request(*_args, **_kwargs):
        raise URLError(f"request failed with {secret}")

    monkeypatch.setattr("tools.check_binance_demo.urlopen", fail_request)

    with pytest.raises(BinanceDemoRequestError) as exc_info:
        _request_json("https://demo-fapi.binance.com/fapi/v3/balance", {})

    assert secret not in str(exc_info.value)


def test_template_placeholders_are_not_accepted_as_credentials() -> None:
    with pytest.raises(ValueError, match="BINANCE_TESTNET_API_KEY"):
        load_demo_config(
            {
                "BINANCE_TESTNET_API_KEY": "your_demo_api_key_here",
                "BINANCE_TESTNET_API_SECRET": "your_demo_api_secret_here",
            }
        )

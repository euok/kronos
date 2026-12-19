"""Practice and testnet broker adapters using urllib's standard HTTP client."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import socket
import tempfile
import threading
import time
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urljoin, urlsplit
from urllib.request import Request, urlopen

import pandas as pd

from services.execution.oms import (
    BrokerAdapter,
    BrokerOrder,
    BrokerPosition,
    BrokerRequestRejectedError,
    BrokerSubmissionUnknownError,
    OrderState,
)
from services.instruments import (
    DEFAULT_INSTRUMENTS,
    quantize_price,
    quantize_quantity,
)
from services.risk.risk_gate import RiskApproval


Transport = Callable[[Request, float], Any]

_OANDA_SYMBOLS = {"EUR/USD": "EUR_USD", "XAU/USD": "XAU_USD"}
_OANDA_REVERSE_SYMBOLS = {value: key for key, value in _OANDA_SYMBOLS.items()}
_BINANCE_SYMBOLS = {"BTC/USDT": "BTCUSDT"}
_BINANCE_REVERSE_SYMBOLS = {value: key for key, value in _BINANCE_SYMBOLS.items()}
_OANDA_GRANULARITIES = {
    "1m": "M1",
    "5m": "M5",
    "15m": "M15",
    "30m": "M30",
    "1h": "H1",
    "4h": "H4",
    "1d": "D",
}


def _default_binance_state_path(endpoint: str, api_key: str) -> Path:
    identity = hashlib.sha256(
        f"{endpoint}\0{api_key}".encode("utf-8")
    ).hexdigest()[:16]
    return Path.home() / ".kronos" / "binance-testnet" / f"{identity}.json"


class BrokerHTTPError(RuntimeError):
    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self.body = body
        super().__init__(f"Broker HTTP {status}: {body[:500]}")


def _validate_endpoint(base_url: str, *, live_hosts: set[str], allow_live: bool) -> str:
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a non-empty HTTPS URL")
    parsed = urlsplit(base_url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("base_url must be HTTPS and cannot include a query or fragment")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("base_url cannot contain embedded credentials")
    if parsed.hostname.lower() in live_hosts and not allow_live:
        raise ValueError("Live broker URL rejected; pass allow_live=True explicitly")
    return base_url.rstrip("/") + "/"


def _format_number(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("broker order values must be finite")
    return format(Decimal(str(value)).normalize(), "f")


def _read_response(response: Any) -> tuple[int, bytes]:
    if isinstance(response, list):
        return 200, json.dumps(response).encode("utf-8")
    if isinstance(response, Mapping):
        if "body" not in response:
            return 200, json.dumps(response).encode("utf-8")
        status = int(response.get("status", 200))
        body = response.get("body", b"{}")
        if isinstance(body, Mapping):
            body = json.dumps(body).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        return status, bytes(body)
    status = int(getattr(response, "status", getattr(response, "code", 200)))
    body = response.read()
    if isinstance(body, str):
        body = body.encode("utf-8")
    return status, body


def _order_state(status: Any) -> OrderState:
    normalized = str(status).upper()
    return {
        "PENDING": OrderState.NEW,
        "NEW": OrderState.NEW,
        "PARTIALLY_FILLED": OrderState.PARTIAL,
        "PARTIAL": OrderState.PARTIAL,
        "FILLED": OrderState.FILLED,
        "CANCELLED": OrderState.CANCELED,
        "CANCELED": OrderState.CANCELED,
        "REJECTED": OrderState.REJECTED,
        "EXPIRED": OrderState.CANCELED,
        "TRIGGERED": OrderState.FILLED,
    }.get(normalized, OrderState.UNKNOWN)


class _UrllibTransport:
    def __init__(
        self,
        *,
        base_url: str,
        transport: Transport | None,
        timeout_seconds: float,
    ) -> None:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        if transport is not None and not callable(transport):
            raise TypeError("transport must be callable")
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self._transport = transport or urlopen

    def _send(
        self,
        request: Request,
        *,
        order_submission: bool = False,
    ) -> Any:
        try:
            response = self._transport(request, self.timeout_seconds)
            try:
                status, body = _read_response(response)
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    close()
        except HTTPError as error:
            body = error.read()
            message = body.decode("utf-8", errors="replace")
            if order_submission and error.code >= 500:
                raise BrokerSubmissionUnknownError(
                    f"HTTP {error.code} during order submission"
                ) from error
            if order_submission and error.code >= 400:
                raise BrokerRequestRejectedError(
                    f"Broker rejected order with HTTP {error.code}: {message[:300]}"
                ) from error
            raise BrokerHTTPError(error.code, message) from error
        except (TimeoutError, socket.timeout, URLError, ConnectionError) as error:
            if order_submission:
                raise BrokerSubmissionUnknownError(
                    f"Network outcome unknown during order submission: {error}"
                ) from error
            raise RuntimeError(f"Broker network request failed: {error}") from error

        text = body.decode("utf-8", errors="replace")
        if status >= 500 and order_submission:
            raise BrokerSubmissionUnknownError(
                f"HTTP {status} during order submission: {text[:300]}"
            )
        if status >= 400 and order_submission:
            raise BrokerRequestRejectedError(
                f"Broker rejected order with HTTP {status}: {text[:300]}"
            )
        if not 200 <= status < 300:
            raise BrokerHTTPError(status, text)
        try:
            payload = json.loads(text or "{}")
        except json.JSONDecodeError as error:
            if order_submission:
                raise BrokerSubmissionUnknownError(
                    "Broker returned an unreadable order-submission response"
                ) from error
            raise RuntimeError("Broker returned invalid JSON") from error
        if not isinstance(payload, (dict, list)):
            raise RuntimeError("Broker response must be a JSON object or array")
        return payload

    def _request(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        json_body: Mapping[str, Any] | None = None,
        query: str | None = None,
        order_submission: bool = False,
    ) -> Any:
        url = urljoin(self.base_url, path.lstrip("/"))
        if query:
            url = f"{url}?{query}"
        data = (
            json.dumps(json_body, separators=(",", ":")).encode("utf-8")
            if json_body is not None
            else None
        )
        request_headers = {"Accept": "application/json"}
        if json_body is not None:
            request_headers["Content-Type"] = "application/json"
        request_headers.update(dict(headers or {}))
        request = Request(
            url,
            data=data,
            headers=request_headers,
            method=method.upper(),
        )
        return self._send(request, order_submission=order_submission)


class OandaPracticeCandleFeed(_UrllibTransport):
    """Fetch completed OANDA practice candles through an injectable transport."""

    def __init__(
        self,
        *,
        token: str | None = None,
        base_url: str = "https://api-fxpractice.oanda.com/v3",
        transport: Transport | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        active_token = token if token is not None else os.environ.get(
            "OANDA_PRACTICE_TOKEN"
        )
        if (
            not isinstance(active_token, str)
            or not active_token
            or "\r" in active_token
            or "\n" in active_token
        ):
            raise ValueError("OANDA_PRACTICE_TOKEN is required")
        endpoint = _validate_endpoint(
            base_url,
            live_hosts={"api-fxtrade.oanda.com"},
            allow_live=False,
        )
        self._headers = {
            "Authorization": f"Bearer {active_token}",
            "Accept-Datetime-Format": "RFC3339",
        }
        super().__init__(
            base_url=endpoint,
            transport=transport,
            timeout_seconds=timeout_seconds,
        )

    def fetch_closed_bars(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
        *,
        now: datetime | None = None,
    ) -> pd.DataFrame:
        instrument = _OANDA_SYMBOLS.get(symbol)
        granularity = _OANDA_GRANULARITIES.get(timeframe.lower())
        if instrument is None or granularity is None:
            raise ValueError("Unsupported OANDA symbol or candle timeframe")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        response = self._request(
            "GET",
            f"instruments/{instrument}/candles",
            headers=self._headers,
            query=urlencode(
                {"granularity": granularity, "count": limit, "price": "M"}
            ),
        )
        rows = []
        for candle in response.get("candles", []):
            if not isinstance(candle, Mapping) or not candle.get("complete", False):
                continue
            midpoint = candle.get("mid")
            if not isinstance(midpoint, Mapping):
                continue
            rows.append(
                {
                    "timestamp": candle["time"],
                    "open": float(midpoint["o"]),
                    "high": float(midpoint["h"]),
                    "low": float(midpoint["l"]),
                    "close": float(midpoint["c"]),
                    "volume": float(candle["volume"]),
                }
            )
        return pd.DataFrame(rows)


class BinanceTestnetKlineFeed(_UrllibTransport):
    """Fetch completed Binance Spot testnet klines with injectable HTTP transport."""

    def __init__(
        self,
        *,
        base_url: str = "https://testnet.binance.vision/api",
        transport: Transport | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        endpoint = _validate_endpoint(
            base_url,
            live_hosts={"api.binance.com"},
            allow_live=False,
        )
        super().__init__(
            base_url=endpoint,
            transport=transport,
            timeout_seconds=timeout_seconds,
        )

    def fetch_closed_bars(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
        *,
        now: datetime | None = None,
    ) -> pd.DataFrame:
        market_symbol = _BINANCE_SYMBOLS.get(symbol)
        if market_symbol is None or timeframe.lower() not in _OANDA_GRANULARITIES:
            raise ValueError("Unsupported Binance testnet symbol or candle timeframe")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        current = now or datetime.now(timezone.utc)
        current_ms = int(current.timestamp() * 1000)
        response = self._request(
            "GET",
            "v3/klines",
            query=urlencode(
                {
                    "symbol": market_symbol,
                    "interval": timeframe.lower(),
                    "limit": limit,
                }
            ),
        )
        rows = []
        for candle in response:
            if not isinstance(candle, (list, tuple)) or len(candle) < 7:
                raise RuntimeError("Binance returned a malformed kline")
            if int(candle[6]) > current_ms:
                continue
            rows.append(
                {
                    "timestamp": datetime.fromtimestamp(
                        int(candle[0]) / 1000,
                        tz=timezone.utc,
                    ),
                    "open": float(candle[1]),
                    "high": float(candle[2]),
                    "low": float(candle[3]),
                    "close": float(candle[4]),
                    "volume": float(candle[5]),
                }
            )
        return pd.DataFrame(rows)


class _UrllibAdapter(_UrllibTransport, BrokerAdapter):
    """BrokerAdapter implementation base using the shared urllib transport."""


class OandaPracticeBrokerAdapter(_UrllibAdapter):
    """OANDA practice adapter with attached stop-loss/take-profit orders."""

    def __init__(
        self,
        *,
        token: str | None = None,
        account_id: str | None = None,
        base_url: str = "https://api-fxpractice.oanda.com/v3",
        allow_live: bool = False,
        transport: Transport | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        if not isinstance(allow_live, bool):
            raise ValueError("allow_live must be a boolean")
        endpoint = _validate_endpoint(
            base_url,
            live_hosts={"api-fxtrade.oanda.com"},
            allow_live=allow_live,
        )
        active_token = token if token is not None else os.environ.get(
            "OANDA_PRACTICE_TOKEN"
        )
        active_account = account_id if account_id is not None else os.environ.get(
            "OANDA_ACCOUNT_ID"
        )
        if (
            not isinstance(active_token, str)
            or not active_token
            or "\r" in active_token
            or "\n" in active_token
            or not isinstance(active_account, str)
            or not active_account
            or any(character in active_account for character in "/?#")
        ):
            raise ValueError(
                "OANDA_PRACTICE_TOKEN and OANDA_ACCOUNT_ID are required"
            )
        self._token = active_token
        self.account_id = active_account
        self._headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept-Datetime-Format": "RFC3339",
        }
        self._known_orders: dict[str, BrokerOrder] = {}
        self._remote_order_ids: dict[str, str] = {}
        super().__init__(
            base_url=endpoint,
            transport=transport,
            timeout_seconds=timeout_seconds,
        )

    def _account_path(self) -> str:
        return quote(self.account_id, safe="")

    def place_order(self, order_id: str, approval: RiskApproval) -> BrokerOrder:
        instrument = _OANDA_SYMBOLS.get(approval.symbol)
        if instrument is None:
            raise BrokerRequestRejectedError(
                f"OANDA adapter does not support {approval.symbol!r}"
            )
        if approval.side not in {"long", "short"}:
            raise BrokerRequestRejectedError("OANDA order side must be long or short")
        signed_units = approval.units if approval.side == "long" else -approval.units
        order_data = {
            "type": "LIMIT",
            "instrument": instrument,
            "units": _format_number(signed_units),
            "price": _format_number(approval.entry_price),
            "timeInForce": "GTC",
            "positionFill": "DEFAULT",
            "clientExtensions": {
                "id": order_id,
                "tag": approval.decision_id,
            },
            "stopLossOnFill": {
                "price": _format_number(approval.stop),
                "timeInForce": "GTC",
            },
            "takeProfitOnFill": {
                "price": _format_number(approval.target),
                "timeInForce": "GTC",
            },
        }
        response = self._request(
            "POST",
            f"accounts/{self._account_path()}/orders",
            headers=self._headers,
            json_body={"order": order_data},
            order_submission=True,
        )
        created = response.get("orderCreateTransaction")
        filled = response.get("orderFillTransaction")
        if not isinstance(created, Mapping) and not isinstance(filled, Mapping):
            raise BrokerSubmissionUnknownError(
                "OANDA response did not identify an accepted order transaction"
            )
        remote_id = str(
            (created or {}).get("id")
            or (filled or {}).get("orderID")
            or order_id
        )
        self._remote_order_ids[order_id] = remote_id
        protection_confirmed = (
            isinstance(response.get("stopLossOrderTransaction"), Mapping)
            and isinstance(response.get("takeProfitOrderTransaction"), Mapping)
        ) or (
            isinstance(created, Mapping)
            and isinstance(created.get("stopLossOnFill"), Mapping)
            and isinstance(created.get("takeProfitOnFill"), Mapping)
        )
        state = OrderState.FILLED if isinstance(filled, Mapping) else OrderState.NEW
        filled_units = approval.units if state is OrderState.FILLED else 0.0
        try:
            filled_units = abs(float((filled or {}).get("units", filled_units)))
        except (TypeError, ValueError):
            filled_units = approval.units if state is OrderState.FILLED else 0.0
        average_fill = None
        if isinstance(filled, Mapping) and filled.get("price") is not None:
            average_fill = float(filled["price"])
        order = BrokerOrder(
            order_id=order_id,
            decision_id=approval.decision_id,
            symbol=approval.symbol,
            side=approval.side,
            units=approval.units,
            filled_units=filled_units,
            entry_price=approval.entry_price,
            stop_loss=approval.stop,
            take_profit=approval.target,
            max_slippage=approval.max_slippage,
            state=state,
            server_side_protection=protection_confirmed,
            average_fill_price=average_fill,
        )
        self._known_orders[order_id] = order
        return order

    def list_orders(self) -> tuple[BrokerOrder, ...]:
        response = self._request(
            "GET",
            f"accounts/{self._account_path()}/orders",
            headers=self._headers,
            query=urlencode({"state": "ALL"}),
        )
        result = []
        for item in response.get("orders", []):
            if not isinstance(item, Mapping):
                continue
            extensions = item.get("clientExtensions") or {}
            order_id = str(extensions.get("id") or "")
            if not order_id:
                continue
            symbol = _OANDA_REVERSE_SYMBOLS.get(str(item.get("instrument")))
            if symbol is None:
                continue
            previous = self._known_orders.get(order_id)
            side = "long" if float(item.get("units", 0.0)) >= 0 else "short"
            units = abs(float(item.get("units", 0.0)))
            state = _order_state(item.get("state"))
            filled_units = (
                units
                if state in {OrderState.FILLED, OrderState.UNKNOWN}
                else abs(float(item.get("filledUnits", 0.0)))
            )
            order = BrokerOrder(
                order_id=order_id,
                decision_id=(
                    previous.decision_id
                    if previous is not None
                    else str(extensions.get("tag") or order_id)
                ),
                symbol=symbol,
                side=side,
                units=units,
                filled_units=filled_units,
                entry_price=float(item.get("price", previous.entry_price if previous else 0)),
                stop_loss=float(
                    (item.get("stopLossOnFill") or {}).get(
                        "price",
                        previous.stop_loss if previous else 0,
                    )
                ),
                take_profit=float(
                    (item.get("takeProfitOnFill") or {}).get(
                        "price",
                        previous.take_profit if previous else 0,
                    )
                ),
                max_slippage=previous.max_slippage if previous else 0.0,
                state=state,
                server_side_protection=(
                    bool(item.get("stopLossOnFill"))
                    and bool(item.get("takeProfitOnFill"))
                ),
                average_fill_price=(
                    float(item["averagePrice"])
                    if item.get("averagePrice") is not None
                    else (previous.average_fill_price if previous else None)
                ),
            )
            self._known_orders[order_id] = order
            self._remote_order_ids[order_id] = str(item.get("id", order_id))
            result.append(order)
        return tuple(result)

    def list_positions(self) -> tuple[BrokerPosition, ...]:
        response = self._request(
            "GET",
            f"accounts/{self._account_path()}/openPositions",
            headers=self._headers,
        )
        positions = []
        for item in response.get("positions", []):
            symbol = _OANDA_REVERSE_SYMBOLS.get(str(item.get("instrument")))
            if symbol is None:
                continue
            for side in ("long", "short"):
                units = abs(float((item.get(side) or {}).get("units", 0.0)))
                if units > 0:
                    positions.append(BrokerPosition(symbol, side, units))
        return tuple(positions)

    def cancel_order(self, order_id: str) -> None:
        remote_id = self._remote_order_ids.get(order_id, order_id)
        self._request(
            "PUT",
            f"accounts/{self._account_path()}/orders/{quote(remote_id, safe='')}/cancel",
            headers=self._headers,
        )

    def flatten_position(self, position: BrokerPosition) -> None:
        instrument = _OANDA_SYMBOLS.get(position.symbol)
        if instrument is None:
            raise ValueError(f"OANDA adapter does not support {position.symbol!r}")
        body = {
            "longUnits" if position.side == "long" else "shortUnits": "ALL"
        }
        self._request(
            "PUT",
            f"accounts/{self._account_path()}/positions/{instrument}/close",
            headers=self._headers,
            json_body=body,
        )


class BinanceTestnetBrokerAdapter(_UrllibAdapter):
    """Signed BTC/USDT testnet adapter using a protected OTOCO order list."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        secret: str | None = None,
        base_url: str = "https://testnet.binance.vision/api",
        allow_live: bool = False,
        transport: Transport | None = None,
        timeout_seconds: float = 10.0,
        recv_window_ms: int = 5000,
        clock_ms: Callable[[], int] = lambda: int(time.time() * 1000),
        flatten_collar_pct: float = 0.01,
        state_path: str | Path | None = None,
    ) -> None:
        if not isinstance(allow_live, bool):
            raise ValueError("allow_live must be a boolean")
        endpoint = _validate_endpoint(
            base_url,
            live_hosts={"api.binance.com"},
            allow_live=allow_live,
        )
        active_key = api_key if api_key is not None else os.environ.get(
            "BINANCE_TESTNET_API_KEY"
        )
        active_secret = secret if secret is not None else os.environ.get(
            "BINANCE_TESTNET_SECRET"
        )
        if (
            not isinstance(active_key, str)
            or not active_key
            or "\r" in active_key
            or "\n" in active_key
            or not isinstance(active_secret, str)
            or not active_secret
        ):
            raise ValueError(
                "BINANCE_TESTNET_API_KEY and BINANCE_TESTNET_SECRET are required"
            )
        if (
            isinstance(recv_window_ms, bool)
            or not isinstance(recv_window_ms, int)
            or recv_window_ms < 1
        ):
            raise ValueError("recv_window_ms must be a positive integer")
        if not callable(clock_ms):
            raise TypeError("clock_ms must be callable")
        if not math.isfinite(flatten_collar_pct) or not 0 < flatten_collar_pct < 1:
            raise ValueError("flatten_collar_pct must be between zero and one")
        self._api_key = active_key
        self._secret = active_secret.encode("utf-8")
        self.recv_window_ms = recv_window_ms
        self._clock_ms = clock_ms
        self.flatten_collar_pct = flatten_collar_pct
        self._known_orders: dict[str, BrokerOrder] = {}
        self._order_list_ids: dict[str, str] = {}
        self._known_client_order_ids: set[str] = set()
        self._state_lock = threading.RLock()
        self._state_path = (
            Path(state_path).expanduser()
            if state_path is not None
            else _default_binance_state_path(endpoint, active_key)
        )
        super().__init__(
            base_url=endpoint,
            transport=transport,
            timeout_seconds=timeout_seconds,
        )
        self._load_order_state()

    def _load_order_state(self) -> None:
        try:
            payload = json.loads(self._state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        if (
            not isinstance(payload, Mapping)
            or payload.get("version") != 1
            or not isinstance(payload.get("orders"), Mapping)
            or not isinstance(payload.get("known_client_order_ids"), list)
            or not isinstance(payload.get("order_list_ids"), Mapping)
        ):
            raise ValueError(f"Invalid Binance order state file: {self._state_path}")

        for order_id, raw_order in payload["orders"].items():
            if not isinstance(order_id, str) or not isinstance(raw_order, Mapping):
                raise ValueError(f"Invalid Binance order state file: {self._state_path}")
            order_fields = dict(raw_order)
            try:
                order_fields["state"] = OrderState(order_fields["state"])
                order = BrokerOrder(**order_fields)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid Binance order state file: {self._state_path}"
                ) from error
            if order.order_id != order_id:
                raise ValueError(f"Invalid Binance order state file: {self._state_path}")
            self._known_orders[order_id] = order

        known_ids = payload["known_client_order_ids"]
        if any(not isinstance(client_id, str) for client_id in known_ids):
            raise ValueError(f"Invalid Binance order state file: {self._state_path}")
        self._known_client_order_ids.update(known_ids)
        self._known_client_order_ids.update(self._known_orders)
        for order_id in self._known_orders:
            self._known_client_order_ids.update(
                (f"{order_id}T", f"{order_id}S")
            )

        for order_id, list_id in payload["order_list_ids"].items():
            if not isinstance(order_id, str) or not isinstance(list_id, str):
                raise ValueError(f"Invalid Binance order state file: {self._state_path}")
            self._order_list_ids[order_id] = list_id
        for order_id in self._known_orders:
            self._order_list_ids.setdefault(order_id, f"{order_id}L")

    def _persist_order_state(self) -> None:
        payload = {
            "version": 1,
            "orders": {
                order_id: {
                    **order.__dict__,
                    "state": order.state.value,
                }
                for order_id, order in self._known_orders.items()
            },
            "known_client_order_ids": sorted(self._known_client_order_ids),
            "order_list_ids": self._order_list_ids,
        }
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._state_path.parent,
                prefix=f".{self._state_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                json.dump(payload, temporary_file, sort_keys=True)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_path, self._state_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def _signed_query(self, params: Mapping[str, Any]) -> str:
        values = {key: value for key, value in params.items() if value is not None}
        values.setdefault("recvWindow", self.recv_window_ms)
        values["timestamp"] = self._clock_ms()
        unsigned = urlencode(values)
        signature = hmac.new(
            self._secret,
            unsigned.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return f"{unsigned}&signature={signature}"

    def _private_request(
        self,
        method: str,
        path: str,
        params: Mapping[str, Any],
        *,
        order_submission: bool = False,
    ) -> Any:
        return self._request(
            method,
            path,
            headers={"X-MBX-APIKEY": self._api_key},
            query=self._signed_query(params),
            order_submission=order_submission,
        )

    def place_order(self, order_id: str, approval: RiskApproval) -> BrokerOrder:
        symbol = _BINANCE_SYMBOLS.get(approval.symbol)
        if symbol is None:
            raise BrokerRequestRejectedError(
                f"Binance testnet adapter does not support {approval.symbol!r}"
            )
        if approval.side != "long":
            raise BrokerRequestRejectedError(
                "Binance Spot OTOCO supports long entry orders only"
            )
        spec = DEFAULT_INSTRUMENTS[approval.symbol]
        entry_price = quantize_price(approval.entry_price, spec, "buy")
        target_price = quantize_price(approval.target, spec, "sell")
        stop_price = quantize_price(approval.stop, spec, "sell")
        stop_limit_price = quantize_price(
            max(float(spec.tick_size), stop_price - float(spec.tick_size)),
            spec,
            "sell",
        )
        list_client_id = f"{order_id}L"
        take_profit_client_id = f"{order_id}T"
        stop_loss_client_id = f"{order_id}S"
        quantity = quantize_quantity(approval.units, spec)
        pending_order = BrokerOrder(
            order_id=order_id,
            decision_id=approval.decision_id,
            symbol=approval.symbol,
            side=approval.side,
            units=quantity,
            filled_units=0.0,
            entry_price=entry_price,
            stop_loss=stop_price,
            take_profit=target_price,
            max_slippage=approval.max_slippage,
            state=OrderState.PENDING,
            server_side_protection=False,
        )
        with self._state_lock:
            self._known_orders[order_id] = pending_order
            self._order_list_ids[order_id] = list_client_id
            self._known_client_order_ids.update(
                (order_id, take_profit_client_id, stop_loss_client_id)
            )
            try:
                self._persist_order_state()
            except OSError:
                self._known_orders.pop(order_id, None)
                self._order_list_ids.pop(order_id, None)
                self._known_client_order_ids.difference_update(
                    (order_id, take_profit_client_id, stop_loss_client_id)
                )
                raise
        params = {
            "symbol": symbol,
            "listClientOrderId": list_client_id,
            "workingType": "LIMIT",
            "workingSide": "BUY",
            "workingClientOrderId": order_id,
            "workingPrice": _format_number(entry_price),
            "workingQuantity": _format_number(quantity),
            "workingTimeInForce": "GTC",
            "pendingSide": "SELL",
            "pendingQuantity": _format_number(quantity),
            "pendingAboveType": "TAKE_PROFIT_LIMIT",
            "pendingAboveClientOrderId": take_profit_client_id,
            "pendingAbovePrice": _format_number(target_price),
            "pendingAboveStopPrice": _format_number(target_price),
            "pendingAboveTimeInForce": "GTC",
            "pendingBelowType": "STOP_LOSS_LIMIT",
            "pendingBelowClientOrderId": stop_loss_client_id,
            "pendingBelowPrice": _format_number(stop_limit_price),
            "pendingBelowStopPrice": _format_number(stop_price),
            "pendingBelowTimeInForce": "GTC",
        }
        try:
            response = self._private_request(
                "POST",
                "v3/orderList/otoco",
                params,
                order_submission=True,
            )
        except BrokerRequestRejectedError:
            with self._state_lock:
                self._known_orders.pop(order_id, None)
                self._order_list_ids.pop(order_id, None)
                self._known_client_order_ids.difference_update(
                    (order_id, take_profit_client_id, stop_loss_client_id)
                )
                self._persist_order_state()
            raise
        reports = response.get("orderReports")
        reported_client_ids = {
            str(report.get("clientOrderId"))
            for report in reports or ()
            if isinstance(report, Mapping)
        }
        protection_confirmed = (
            isinstance(reports, list)
            and response.get("orderListId") is not None
            and {
                order_id,
                take_profit_client_id,
                stop_loss_client_id,
            }.issubset(reported_client_ids)
        )
        working = next(
            (
                report
                for report in reports or ()
                if str(report.get("clientOrderId")) == order_id
            ),
            {},
        )
        state = _order_state(working.get("status", "NEW"))
        filled_units = float(working.get("executedQty", 0.0))
        if state is OrderState.UNKNOWN:
            filled_units = quantity
        average_fill = None
        if filled_units > 0:
            cumulative_quote = float(working.get("cummulativeQuoteQty", 0.0))
            average_fill = (
                cumulative_quote / filled_units
                if cumulative_quote > 0
                else entry_price
            )
        order = BrokerOrder(
            order_id=order_id,
            decision_id=approval.decision_id,
            symbol=approval.symbol,
            side=approval.side,
            units=quantity,
            filled_units=filled_units,
            entry_price=entry_price,
            stop_loss=stop_price,
            take_profit=target_price,
            max_slippage=approval.max_slippage,
            state=state,
            server_side_protection=protection_confirmed,
            average_fill_price=average_fill,
        )
        with self._state_lock:
            self._known_orders[order_id] = order
            self._order_list_ids[order_id] = list_client_id
            self._persist_order_state()
        return order

    def list_orders(self) -> tuple[BrokerOrder, ...]:
        open_orders = self._private_request("GET", "v3/openOrders", {})
        orders: list[BrokerOrder] = []
        with self._state_lock:
            known_ids = set(self._known_client_order_ids)
            known_orders = tuple(self._known_orders.items())
        for item in open_orders if isinstance(open_orders, list) else ():
            if not isinstance(item, Mapping):
                continue
            client_id = str(item.get("clientOrderId", ""))
            if not client_id or client_id in known_ids:
                continue
            symbol = _BINANCE_REVERSE_SYMBOLS.get(str(item.get("symbol")))
            if symbol is None:
                continue
            quantity = float(item.get("origQty", 0.0))
            if quantity <= 0:
                continue
            order_id = client_id
            orders.append(
                BrokerOrder(
                    order_id=order_id,
                    decision_id=f"unmapped:{client_id}",
                    symbol=symbol,
                    side="long" if item.get("side") == "BUY" else "short",
                    units=quantity,
                    filled_units=quantity,
                    entry_price=float(item.get("price", 1.0)),
                    stop_loss=float(item.get("stopPrice", item.get("price", 1.0))),
                    take_profit=float(item.get("price", 1.0)),
                    max_slippage=0.0,
                    state=OrderState.UNKNOWN,
                    server_side_protection=False,
                    average_fill_price=float(item.get("price", 1.0)),
                )
            )
        for order_id, previous in known_orders:
            symbol = _BINANCE_SYMBOLS[previous.symbol]
            try:
                response = self._private_request(
                    "GET",
                    "v3/order",
                    {
                        "symbol": symbol,
                        "origClientOrderId": order_id,
                    },
                )
            except BrokerHTTPError as error:
                if error.status == 400 and "-2013" in error.body:
                    orders.append(
                        BrokerOrder(
                            **{
                                **previous.__dict__,
                                "state": OrderState.UNKNOWN,
                                "filled_units": previous.units,
                                "average_fill_price": previous.entry_price,
                            }
                        )
                    )
                    continue
                raise
            state = _order_state(response.get("status"))
            filled_units = float(response.get("executedQty", 0.0))
            if state is OrderState.UNKNOWN:
                filled_units = previous.units
            average_fill = previous.average_fill_price
            cumulative_quote = float(response.get("cummulativeQuoteQty", 0.0))
            if filled_units > 0 and cumulative_quote > 0:
                average_fill = cumulative_quote / filled_units
            order = BrokerOrder(
                **{
                    **previous.__dict__,
                    "state": state,
                    "filled_units": filled_units,
                    "average_fill_price": average_fill,
                }
            )
            with self._state_lock:
                self._known_orders[order_id] = order
                self._persist_order_state()
            orders.append(order)
        return tuple(orders)

    def list_positions(self) -> tuple[BrokerPosition, ...]:
        response = self._private_request("GET", "v3/account", {})
        balances = response.get("balances", [])
        if not isinstance(balances, list):
            raise ValueError("Binance account response has invalid balances")
        spec = DEFAULT_INSTRUMENTS["BTC/USDT"]
        units = Decimal("0")
        for balance in balances:
            if not isinstance(balance, Mapping) or balance.get("asset") != "BTC":
                continue
            try:
                free = Decimal(str(balance.get("free", "0")))
                locked = Decimal(str(balance.get("locked", "0")))
            except (InvalidOperation, TypeError, ValueError) as error:
                raise ValueError("Binance account response has invalid BTC balance") from error
            if (
                not free.is_finite()
                or not locked.is_finite()
                or free < 0
                or locked < 0
            ):
                raise ValueError("Binance account response has invalid BTC balance")
            units += free + locked
        if units >= spec.min_lot:
            return (BrokerPosition("BTC/USDT", "long", float(units)),)
        return ()

    def cancel_order(self, order_id: str) -> None:
        order = self._known_orders.get(order_id)
        if order is None:
            raise KeyError(f"Unknown order {order_id}")
        self._private_request(
            "DELETE",
            "v3/orderList",
            {
                "symbol": _BINANCE_SYMBOLS[order.symbol],
                "listClientOrderId": self._order_list_ids.get(
                    order_id,
                    f"{order_id}L",
                ),
            },
        )

    def flatten_position(self, position: BrokerPosition) -> None:
        symbol = _BINANCE_SYMBOLS.get(position.symbol)
        if symbol is None or position.side != "long":
            raise ValueError("Binance Spot flatten supports BTC/USDT long positions only")
        spec = DEFAULT_INSTRUMENTS[position.symbol]
        quantity = quantize_quantity(position.units, spec)
        ticker = self._request("GET", "v3/ticker/price", query=urlencode({"symbol": symbol}))
        reference = float(ticker["price"])
        protected_limit = quantize_price(
            reference * (1 - self.flatten_collar_pct),
            spec,
            "sell",
        )
        self._private_request(
            "POST",
            "v3/order",
            {
                "symbol": symbol,
                "side": "SELL",
                "type": "LIMIT",
                "timeInForce": "IOC",
                "quantity": _format_number(quantity),
                "price": _format_number(protected_limit),
            },
            order_submission=True,
        )


__all__ = [
    "BinanceTestnetBrokerAdapter",
    "BinanceTestnetKlineFeed",
    "BrokerHTTPError",
    "OandaPracticeBrokerAdapter",
    "OandaPracticeCandleFeed",
]

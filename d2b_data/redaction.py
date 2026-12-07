"""Sanitización centralizada de secretos en logs, alertas y errores persistidos.

Mantiene un registro en memoria de secretos vistos en ejecución, combina sus
variantes con las variables de entorno sensibles y aplica reglas por patrón
para evitar que tokens, llaves o URLs de webhook queden expuestos.
"""

import os
import re
import threading
import urllib.parse
from typing import Any, Iterable

REDACTED = "[REDACTED]"

_MIN_SECRET_LENGTH = 8
_SENSITIVE_KEY_TOKENS = (
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "API_KEY",
    "APIKEY",
    "PRIVATE_KEY",
    "WEBHOOK",
    "ACCESS_KEY",
    "CREDENTIAL",
)
_EXCLUDED_KEY_EXACT = frozenset({"GOOGLE_APPLICATION_CREDENTIALS"})
_EXCLUDED_KEY_SUFFIXES = (
    "_PATH",
    "_FILE",
    "_DIR",
    "_ENABLED",
    "_ACTIVE",
    "_MODE",
    "_TYPE",
    "_NAME",
)

_LOCK = threading.Lock()
_REGISTERED_SECRETS: set[str] = set()

_PATTERN_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(in header value:\s*)(['\"])(?:\\.|[^'\"])*\2"),
        rf"\1'{REDACTED}'",
    ),
    (
        re.compile(r"(in header value:\s*['\"])[^\r\n']*$"),
        rf"\1{REDACTED}",
    ),
    (
        re.compile(
            r"(?i)((?:authorization|access[-_]token|x-api-key|x-auth-token)"
            r"\s*[:=]\s*(?:bearer\s+)?)(['\"]?)[^\s'\",;}\)]+\2"
        ),
        rf"\1{REDACTED}",
    ),
    (
        re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9._~+/=-]{12,}"),
        rf"\1{REDACTED}",
    ),
    (
        re.compile(
            r"(?i)([?&](?:access_token|refresh_token|api_key|apikey|"
            r"client_secret|app_secret|token|secret|key)=)[^&\s'\"}\)]+"
        ),
        rf"\1{REDACTED}",
    ),
    (
        re.compile(
            r"(?i)(['\"](?:access_token|refresh_token|client_secret|"
            r"app_secret|developer_token|api_key|private_key|webhook_url|"
            r"tiktok_ads_token|secret)['\"]\s*:\s*['\"])(?:\\.|[^'\"])+(['\"])"
        ),
        rf"\1{REDACTED}\2",
    ),
    (
        re.compile(r"\bEAA[A-Za-z0-9]{20,}"),
        REDACTED,
    ),
    (
        re.compile(r"\bya29\.[A-Za-z0-9._-]{15,}"),
        REDACTED,
    ),
    (
        re.compile(r"\b1//[A-Za-z0-9._-]{20,}"),
        REDACTED,
    ),
    (
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?"
            r"-----END [A-Z ]*PRIVATE KEY-----"
        ),
        REDACTED,
    ),
    (
        re.compile(r"https?://[^\s'\"<>]*webhook[^\s'\"<>]*", re.IGNORECASE),
        REDACTED,
    ),
)


def _is_sensitive_env_key(key: str) -> bool:
    """Determina si una variable de entorno suele contener un secreto."""
    upper = key.upper()
    if upper in _EXCLUDED_KEY_EXACT:
        return False
    if any(upper.endswith(suffix) for suffix in _EXCLUDED_KEY_SUFFIXES):
        return False
    if upper.endswith("_URL") and "WEBHOOK" not in upper:
        return False
    return any(token in upper for token in _SENSITIVE_KEY_TOKENS)


def register_secret(value: str | None) -> None:
    """Registra un secreto en memoria para que `redact_secrets` lo oculte.

    Args:
        value: Secreto a proteger; se ignoran valores nulos o muy cortos.
    """
    if not isinstance(value, str):
        return
    if len(value.strip()) < _MIN_SECRET_LENGTH:
        return
    with _LOCK:
        _REGISTERED_SECRETS.add(value)


def clear_registered_secrets() -> None:
    """Limpia el registro en memoria (principalmente para tests)."""
    with _LOCK:
        _REGISTERED_SECRETS.clear()


def _collect_variants(candidates: Iterable[str | None]) -> list[str]:
    """Expande cada secreto a sus formas literal, stripped, escaped y URL-encoded."""
    variants: set[str] = set()
    for raw in candidates:
        if not isinstance(raw, str):
            continue
        stripped = raw.strip()
        if len(stripped) < _MIN_SECRET_LENGTH:
            continue
        for variant in (
            raw,
            stripped,
            raw.encode("unicode_escape").decode("ascii"),
            urllib.parse.quote(stripped, safe=""),
        ):
            if len(variant) >= _MIN_SECRET_LENGTH:
                variants.add(variant)
    return sorted(variants, key=len, reverse=True)


def redact_secrets(text: Any, extra_secrets: Iterable[str | None] = ()) -> str:
    """Oculta secretos conocidos y patrones sensibles dentro de un texto.

    Args:
        text: Mensaje, excepción u objeto a convertir a texto y sanitizar.
        extra_secrets: Secretos adicionales relevantes para la llamada actual.

    Returns:
        Texto sanitizado con los secretos reemplazados por `[REDACTED]`.
    """
    if text is None:
        return ""
    result = text if isinstance(text, str) else str(text)
    if not result:
        return result

    env_secrets = [
        val for key, val in os.environ.items() if _is_sensitive_env_key(key) and val
    ]
    with _LOCK:
        registered = list(_REGISTERED_SECRETS)

    for secret in _collect_variants([*env_secrets, *registered, *extra_secrets]):
        if secret in result:
            result = result.replace(secret, REDACTED)

    for pattern, replacement in _PATTERN_REDACTIONS:
        result = pattern.sub(replacement, result)

    return result

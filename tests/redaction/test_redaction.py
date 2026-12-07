"""Tests para la sanitización centralizada de secretos en d2b_data.redaction."""

import pytest

from d2b_data.redaction import (
    REDACTED,
    clear_registered_secrets,
    redact_secrets,
    register_secret,
)


@pytest.fixture(autouse=True)
def reset_registry():
    """Aísla el registro global de secretos entre tests."""
    clear_registered_secrets()
    yield
    clear_registered_secrets()


def test_redacts_sensitive_env_var_in_raw_stripped_escaped_and_url_forms(monkeypatch):
    """Variables sensibles se ocultan en texto plano, repr() con \\n y URL-encoded."""
    secret = "tok_9f8e7d6c5b4a3210\n"
    monkeypatch.setenv("TIKTOK_ADS_TOKEN", secret)

    raw_msg = f"error literal: {secret}"
    repr_msg = f"Invalid header value: {secret!r}"
    url_msg = "GET https://api.example.com?token=tok_9f8e7d6c5b4a3210"

    assert "tok_9f8e7d6c5b4a3210" not in redact_secrets(raw_msg)
    assert redact_secrets(repr_msg) == f"Invalid header value: '{REDACTED}'"
    assert "tok_9f8e7d6c5b4a3210" not in redact_secrets(url_msg)


def test_ignores_non_secret_env_vars_like_paths_and_flags(monkeypatch):
    """Paths y flags como GOOGLE_APPLICATION_CREDENTIALS no se redactan."""
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/secrets/service_account.json")
    monkeypatch.setenv("ALERTS_TOKEN_PATH", "/tmp/token_file.json")

    text = "Using /secrets/service_account.json and /tmp/token_file.json"
    assert redact_secrets(text) == text


def test_registered_secret_is_scrubbed_even_without_env(monkeypatch):
    """Un secreto registrado en memoria se redacta aunque no esté en os.environ."""
    secret = "registered_secret_value_12345"
    register_secret(secret)

    out = redact_secrets(f"failed calling api with {secret}")
    assert secret not in out
    assert REDACTED in out


def test_redacts_invalid_header_pattern_including_truncated():
    """Oculta valores de InvalidHeader incluso si el mensaje viene truncado."""
    full_err = (
        "Invalid leading whitespace, reserved character(s), or return "
        "character(s) in header value: 'unregistered_hex_secret_987654\n'"
    )
    truncated_err = (
        "Invalid leading whitespace, reserved character(s), or return "
        "character(s) in header value: 'unregistered_hex_secret_987654"
    )

    assert "unregistered_hex_secret_987654" not in redact_secrets(full_err)
    assert f"in header value: '{REDACTED}'" in redact_secrets(full_err)
    assert "unregistered_hex_secret_987654" not in redact_secrets(truncated_err)
    assert REDACTED in redact_secrets(truncated_err)


def test_redacts_headers_bearer_query_json_tokens_pem_and_webhooks():
    """Cubre Bearer, query params, campos JSON, Meta/Google OAuth, PEM y webhooks."""
    samples = [
        ("Authorization: Bearer abcdef1234567890XYZ", "abcdef1234567890XYZ"),
        ("Access-Token: my_tiktok_header_secret", "my_tiktok_header_secret"),
        ("https://api.example.com/v1?access_token=tok_query_12345&x=1", "tok_query_12345"),
        ('{"refresh_token": "ref_secret_abcdef123"}', "ref_secret_abcdef123"),
        ("Token Meta EAA1234567890ABCDEFGHIJKLMN", "EAA1234567890ABCDEFGHIJKLMN"),
        ("Google ya29.a0AfH6SMC_1234567890abcdef", "ya29.a0AfH6SMC_1234567890abcdef"),
        (
            "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0B\n-----END PRIVATE KEY-----",
            "MIIEvQIBADANBgkqhkiG9w0B",
        ),
        ("https://chat.googleapis.com/v1/spaces/AAA/webhook?key=123", "chat.googleapis.com"),
    ]
    for raw, secret_part in samples:
        redacted = redact_secrets(raw)
        assert secret_part not in redacted
        assert REDACTED in redacted


def test_preserves_normal_operational_identifiers():
    """IDs numéricos de cuentas, destinos BQ y fechas permanecen intactos."""
    msg = (
        "Advertiser 7289151914388865025 | 2026-12-06 -> 2026-12-06 | "
        "d2b-axonpharma-454219.raw_tiktok.tiktok_* | HTTP 503"
    )
    assert redact_secrets(msg) == msg

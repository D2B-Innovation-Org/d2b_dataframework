import logging
from contextlib import contextmanager

import pytest
import requests

from d2b_data.workflow_logger import WorkflowLogger


WEBHOOK = "https://example.com/hook"


@contextmanager
def capture(wf, caplog):
    """Routes the logger's records into caplog.

    WorkflowLogger sets propagate=False, so records never reach the root
    logger that caplog listens on by default. Attaching caplog's own handler
    to the instance is what makes the assertions see anything.
    """
    caplog.clear()
    caplog.handler.setLevel(logging.NOTSET)
    wf.logger.addHandler(caplog.handler)
    try:
        yield caplog
    finally:
        wf.logger.removeHandler(caplog.handler)


def build(name="wf-test", **kwargs):
    return WorkflowLogger(workflow_name=name, **kwargs)


# --------------------------------------------------------------------- #
# Construcción
# --------------------------------------------------------------------- #
def test_instance_is_created_with_defaults():
    """Defaults enable both logging and alerts."""
    wf = build()
    assert wf.workflow_name == "wf-test"
    assert wf.active is True
    assert wf.alerts_enabled is True
    assert wf.webhook_url is None


def test_console_handler_is_configured():
    """A stream handler with the expected format is attached."""
    wf = build("wf-handler")
    assert len(wf.logger.handlers) == 1
    handler = wf.logger.handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    assert "%(levelname)s" in handler.formatter._fmt


def test_handler_is_not_duplicated_on_second_instance():
    """Two loggers with the same name must not stack handlers."""
    build("wf-dup")
    wf = build("wf-dup")
    assert len(wf.logger.handlers) == 1


def test_propagate_is_disabled():
    """Messages must not bubble up to the root logger and print twice."""
    assert build("wf-prop").logger.propagate is False


def test_custom_level_is_applied():
    """The level argument reaches both the logger and its handler."""
    wf = build("wf-level", level=logging.DEBUG)
    assert wf.logger.level == logging.DEBUG
    assert wf.logger.handlers[0].level == logging.DEBUG


# --------------------------------------------------------------------- #
# Niveles de log
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("method,level", [
    ("debug", "DEBUG"),
    ("info", "INFO"),
    ("warning", "WARNING"),
    ("error", "ERROR"),
])
def test_each_level_emits_a_record(method, level, caplog):
    """Every level method emits a record at its own severity."""
    wf = build("wf-levels", level=logging.DEBUG, alerts_enabled=False)
    with capture(wf, caplog):
        getattr(wf, method)("mensaje de prueba")
    assert caplog.records[-1].levelname == level
    assert caplog.records[-1].message == "mensaje de prueba"


def test_critical_emits_a_record(caplog):
    """critical logs at CRITICAL severity."""
    wf = build("wf-crit", alerts_enabled=False)
    with capture(wf, caplog):
        wf.critical("todo mal")
    assert caplog.records[-1].levelname == "CRITICAL"


@pytest.mark.parametrize("method", ["debug", "info", "warning", "error", "critical"])
def test_active_false_silences_every_level(method, caplog):
    """active=False suppresses all log output."""
    wf = build("wf-silent", active=False, level=logging.DEBUG, alerts_enabled=False)
    with capture(wf, caplog):
        getattr(wf, method)("no debería aparecer")
    assert caplog.records == []


def test_error_forwards_exc_info(caplog, mocker):
    """exc_info is passed through to the underlying logger."""
    wf = build("wf-exc")
    spy = mocker.spy(wf.logger, "error")
    wf.error("falló", exc_info=True)
    assert spy.call_args.kwargs["exc_info"] is True


# --------------------------------------------------------------------- #
# set_workflow_name
# --------------------------------------------------------------------- #
def test_set_workflow_name_updates_both_names():
    """Renaming updates the attribute and the underlying logger name."""
    wf = build("wf-old")
    wf.set_workflow_name("wf-new")
    assert wf.workflow_name == "wf-new"
    assert wf.logger.name == "wf-new"


# --------------------------------------------------------------------- #
# Aislamiento entre instancias (instancias tibias de Cloud Run)
# --------------------------------------------------------------------- #
class TestInstanceIsolation:
    """Each WorkflowLogger owns its logger; nothing leaks between requests."""

    def test_same_name_gives_distinct_loggers(self) -> None:
        """Two instances with the same name do not share the logging.Logger."""
        first, second = build("wf-iso"), build("wf-iso")
        assert first.logger is not second.logger

    def test_rename_does_not_leak_to_next_instance(self) -> None:
        """A rename in one request is not inherited by the next one."""
        previous_request = build("el-test")
        previous_request.set_workflow_name("D2B - Tanner")

        next_request = build("el-test")

        assert next_request.workflow_name == "el-test"
        assert next_request.logger.name == "el-test"

    def test_level_does_not_leak_between_instances(self) -> None:
        """A DEBUG instance does not change the level of another one."""
        quiet = build("wf-iso-level", level=logging.INFO)
        build("wf-iso-level", level=logging.DEBUG)
        assert quiet.logger.level == logging.INFO

    def test_logger_is_not_in_global_registry(self) -> None:
        """The private logger is not reachable through logging.getLogger."""
        wf = build("wf-iso-registry")
        assert logging.getLogger("wf-iso-registry") is not wf.logger

    def test_records_carry_their_own_name(self, caplog) -> None:
        """Log lines use the name of their own instance, not a renamed one."""
        renamed = build("wf-iso-rec")
        renamed.set_workflow_name("otro-cliente")
        wf = build("wf-iso-rec")
        with capture(wf, caplog):
            wf.info("hola")
        assert caplog.records[-1].name == "wf-iso-rec"


# --------------------------------------------------------------------- #
# Alertas por webhook
# --------------------------------------------------------------------- #
def test_critical_sends_alert_when_webhook_configured(mocker):
    """A critical with a webhook posts the message with the workflow prefix."""
    post = mocker.patch("d2b_data.workflow_logger.requests.post")
    wf = build("wf-alert", webhook_url=WEBHOOK)

    wf.critical("BigQuery caído")

    post.assert_called_once()
    assert post.call_args.args[0] == WEBHOOK
    assert post.call_args.kwargs["json"] == {"message": "[wf-alert] BigQuery caído"}
    assert post.call_args.kwargs["timeout"] == 15


def test_critical_skips_alert_when_alerts_disabled(mocker):
    """alerts_enabled=False never hits the network."""
    post = mocker.patch("d2b_data.workflow_logger.requests.post")
    build("wf-noalert", alerts_enabled=False, webhook_url=WEBHOOK).critical("x")
    post.assert_not_called()


def test_critical_skips_alert_when_send_alert_false(mocker):
    """send_alert=False suppresses the alert for a single call."""
    post = mocker.patch("d2b_data.workflow_logger.requests.post")
    build("wf-nosend", webhook_url=WEBHOOK).critical("x", send_alert=False)
    post.assert_not_called()


def test_alert_without_webhook_logs_a_warning(caplog):
    """Without a webhook URL the alert is skipped with a warning."""
    wf = build("wf-nourl")
    with capture(wf, caplog):
        wf.critical("sin webhook")
    assert any("webhook_url no está configurado" in r.message for r in caplog.records)


def test_alert_logs_error_on_http_failure(caplog, mocker):
    """A failing webhook is logged, never raised."""
    response = mocker.MagicMock()
    response.raise_for_status.side_effect = requests.HTTPError("500")
    mocker.patch("d2b_data.workflow_logger.requests.post", return_value=response)

    wf = build("wf-httpfail", webhook_url=WEBHOOK)
    with capture(wf, caplog):
        wf.critical("boom")
    assert any("No se pudo enviar la alerta" in r.message for r in caplog.records)


def test_alert_logs_error_on_connection_failure(caplog, mocker):
    """A network error is caught the same way."""
    mocker.patch(
        "d2b_data.workflow_logger.requests.post",
        side_effect=requests.ConnectionError("sin red"),
    )
    wf = build("wf-connfail", webhook_url=WEBHOOK)
    with capture(wf, caplog):
        wf.critical("boom")
    assert any("No se pudo enviar la alerta" in r.message for r in caplog.records)


def test_alert_logs_success(caplog, mocker):
    """A successful alert is confirmed in the log."""
    mocker.patch("d2b_data.workflow_logger.requests.post", return_value=mocker.MagicMock())
    wf = build("wf-ok", webhook_url=WEBHOOK)
    with capture(wf, caplog):
        wf.critical("boom")
    assert any("Alerta crítica enviada" in r.message for r in caplog.records)


def test_alert_is_sent_even_when_logging_is_inactive(mocker):
    """active=False silences logs but must not silence alerts."""
    post = mocker.patch("d2b_data.workflow_logger.requests.post")
    build("wf-inactive", active=False, webhook_url=WEBHOOK).critical("boom")
    post.assert_called_once()


# --------------------------------------------------------------------- #
# Compatibilidad con Verbose
# --------------------------------------------------------------------- #
def test_log_is_an_alias_of_info(caplog):
    """log() writes an INFO record, like Verbose.log did."""
    wf = build("wf-log")
    with capture(wf, caplog):
        wf.log("hola")
    assert [(r.levelno, r.message) for r in caplog.records] == [(logging.INFO, "hola")]


def test_log_respects_active_flag(caplog):
    """log() is silent when the logger is inactive."""
    wf = build("wf-log-off", active=False)
    with capture(wf, caplog):
        wf.log("hola")
    assert caplog.records == []


def test_critical_uses_current_workflow_name_in_alert(mocker):
    """current_workflow_name overrides the instance name in the alert prefix."""
    post = mocker.patch("d2b_data.workflow_logger.requests.post")
    wf = build("wf-base", webhook_url=WEBHOOK)

    wf.critical("CSV malformado", current_workflow_name="el-facebook")

    assert post.call_args.kwargs["json"] == {"message": "[el-facebook] CSV malformado"}


def test_critical_without_current_workflow_name_keeps_instance_name(mocker):
    """Passing None falls back to the instance workflow_name."""
    post = mocker.patch("d2b_data.workflow_logger.requests.post")
    build("wf-keep", webhook_url=WEBHOOK).critical("x", current_workflow_name=None)
    assert post.call_args.kwargs["json"] == {"message": "[wf-keep] x"}


# --------------------------------------------------------------------- #
# resolve_logger
# --------------------------------------------------------------------- #
def test_resolve_logger_returns_new_parameter_without_warning(recwarn):
    """Only `logger` given: returned as is, no deprecation warning."""
    from d2b_data.workflow_logger import resolve_logger

    sentinel = object()
    assert resolve_logger(sentinel, None, "X") is sentinel
    assert len(recwarn) == 0


def test_resolve_logger_accepts_deprecated_alias_with_warning():
    """Only `verbose_logger` given: used, with a DeprecationWarning naming the owner."""
    from d2b_data.workflow_logger import resolve_logger

    sentinel = object()
    with pytest.warns(DeprecationWarning, match="Owner: el parámetro 'verbose_logger'"):
        assert resolve_logger(None, sentinel, "Owner") is sentinel


def test_resolve_logger_prefers_new_parameter_when_both_given():
    """Both given: `logger` wins and the alias still warns."""
    from d2b_data.workflow_logger import resolve_logger

    new, old = object(), object()
    with pytest.warns(DeprecationWarning):
        assert resolve_logger(new, old, "X") is new


def test_resolve_logger_none_when_neither_given():
    """Neither given: None, so each class builds its default logger."""
    from d2b_data.workflow_logger import resolve_logger

    assert resolve_logger(None, None, "X") is None


# --------------------------------------------------------------------- #
# Sanitización de secretos en logs, tracebacks y alertas
# --------------------------------------------------------------------- #
def test_logger_redacts_secrets_in_logs_tracebacks_and_alerts(
    monkeypatch, mocker, capsys
):
    """Secrets are redacted from stdout/Cloud Logging, tracebacks, and webhook alerts."""
    secret = "super_secret_hex_token_99887766"
    webhook = "https://hooks.example.com/services/T1/B1/secret_hook_xyz"
    monkeypatch.setenv("TIKTOK_ADS_TOKEN", secret)

    post = mocker.patch("d2b_data.workflow_logger.requests.post")
    wf = build("wf-redact", webhook_url=webhook)

    try:
        raise ValueError(f"boom with {secret}")
    except ValueError:
        wf.critical(f"falló con {secret}", exc_info=True)

    err_stream = capsys.readouterr().err
    assert secret not in err_stream
    assert "[REDACTED]" in err_stream

    sent_msg = post.call_args.kwargs["json"]["message"]
    assert secret not in sent_msg
    assert "[REDACTED]" in sent_msg


def test_failed_webhook_alert_redacts_webhook_url(mocker, caplog, capsys):
    """If requests.post fails with the webhook URL in the exception, it is redacted."""
    webhook = "https://hooks.example.com/services/T1/B1/private_hook_999"
    mocker.patch(
        "d2b_data.workflow_logger.requests.post",
        side_effect=requests.ConnectionError(f"failed posting to {webhook}"),
    )

    wf = build("wf-hook-leak", webhook_url=webhook)
    with capture(wf, caplog):
        wf.critical("error normal")

    err_stream = capsys.readouterr().err
    assert webhook not in err_stream
    assert all(webhook not in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------- #
# JSON estructurado en Cloud Run
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("env_var", ["K_SERVICE", "FUNCTION_TARGET", "CLOUD_RUN_JOB"])
def test_cloud_run_env_enables_structured_json_automatically(monkeypatch, capsys, env_var):
    """Cloud Run runtime env vars activate single-line JSON output with severity."""
    import json

    monkeypatch.delenv("D2B_STRUCTURED_LOGS", raising=False)
    monkeypatch.setenv(env_var, "llm-analytics")

    wf = build("llm-analytics | Claro", alerts_enabled=False)
    assert wf.structured is True

    wf.error("Anthropic API request failed: 429")
    raw_line = capsys.readouterr().err.strip()
    assert "\n" not in raw_line

    parsed = json.loads(raw_line)
    assert parsed["severity"] == "ERROR"
    assert parsed["workflow_name"] == "llm-analytics | Claro"
    assert parsed["logger"] == "WorkflowLogger"
    assert "| ERROR | llm-analytics | Claro | Anthropic API request failed: 429" in parsed["message"]


def test_structured_logs_env_override_controls_mode(monkeypatch):
    """D2B_STRUCTURED_LOGS overrides K_SERVICE detection in both directions."""
    monkeypatch.setenv("K_SERVICE", "svc")
    monkeypatch.setenv("D2B_STRUCTURED_LOGS", "0")
    assert build("wf-off").structured is False

    monkeypatch.delenv("K_SERVICE", raising=False)
    monkeypatch.setenv("D2B_STRUCTURED_LOGS", "true")
    assert build("wf-on").structured is True


def test_structured_json_keeps_multiline_traceback_in_single_line_and_redacts(
    monkeypatch, capsys
):
    """Tracebacks stay inside one JSON line and redact secrets in message and extra fields."""
    import json

    secret = "ya29.a0AfH6SMB_super_secret_oauth_token_123456"
    wf = build(
        "llm-analytics | VTR",
        alerts_enabled=False,
        structured=True,
        context={"client": "VTR"},
    )
    wf.set_context(auth_hint=f"Bearer {secret}")

    try:
        raise RuntimeError(f"upstream failed with {secret}")
    except RuntimeError:
        wf.critical(
            "Error en fase IA",
            exc_info=True,
            extra={"llm_model": "claude-sonnet-5-5"},
        )

    lines = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
    assert len(lines) == 1

    parsed = json.loads(lines[0])
    assert parsed["severity"] == "CRITICAL"
    assert parsed["client"] == "VTR"
    assert parsed["llm_model"] == "claude-sonnet-5-5"
    assert secret not in lines[0]
    assert "[REDACTED]" in parsed["message"]
    assert "[REDACTED]" in parsed["auth_hint"]
    assert "RuntimeError" in parsed["message"]


def test_structured_context_is_isolated_between_instances(capsys):
    """Context fields on one WorkflowLogger never leak to another instance."""
    import json

    first = build("wf-ctx", structured=True, alerts_enabled=False)
    first.set_context(client="Claro", temp="borrar")
    first.set_context(temp=None)

    second = build("wf-ctx", structured=True, alerts_enabled=False)

    first.info("uno")
    second.info("dos")

    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.strip()]
    assert lines[0]["client"] == "Claro"
    assert "temp" not in lines[0]
    assert "client" not in lines[1]


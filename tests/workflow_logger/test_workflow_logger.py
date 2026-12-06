import logging
from contextlib import contextmanager

import pytest
import requests

from d2b_data.workflow_logger import (
    DEFAULT_MAX_ALERT_LENGTH,
    WorkflowLogger,
    sanitize_alert_message,
)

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
    """Defaults enable logging, alerts, traceback on active exceptions, and cap."""
    wf = build()
    assert wf.workflow_name == "wf-test"
    assert wf.active is True
    assert wf.alerts_enabled is True
    assert wf.webhook_url is None
    assert wf.traceback is True
    assert wf.max_alert_length == DEFAULT_MAX_ALERT_LENGTH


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
# Traceback automático en logs vs sanitización en webhook
# --------------------------------------------------------------------- #
class TestTracebackAndSanitization:
    """Tracebacks belong in Cloud Logging, never in Google Chat webhooks."""

    def test_traceback_true_attaches_exc_info_inside_except(self, caplog, mocker):
        post = mocker.patch("d2b_data.workflow_logger.requests.post")
        wf = build("wf-tb", webhook_url=WEBHOOK, traceback=True)
        with capture(wf, caplog):
            try:
                raise ValueError("token expirado")
            except ValueError as exc:
                wf.critical(f"Fallo: {exc}")

        crit = next(r for r in caplog.records if r.levelname == "CRITICAL")
        assert crit.exc_info is not None
        assert crit.exc_info[0] is ValueError
        assert post.call_args.kwargs["json"] == {"message": "[wf-tb] Fallo: token expirado"}

    def test_error_attaches_exc_info_when_traceback_true(self, caplog):
        wf = build("wf-err-tb", alerts_enabled=False, traceback=True)
        with capture(wf, caplog):
            try:
                raise RuntimeError("boom")
            except RuntimeError as exc:
                wf.error(f"Error: {exc}")

        err = next(r for r in caplog.records if r.levelname == "ERROR")
        assert err.exc_info is not None
        assert err.exc_info[0] is RuntimeError

    def test_traceback_true_outside_except_leaves_exc_info_falsy(self, caplog):
        wf = build("wf-no-exc", alerts_enabled=False, traceback=True)
        with capture(wf, caplog):
            wf.critical("Fallo de validación")

        assert not caplog.records[-1].exc_info

    def test_traceback_false_inside_except_skips_exc_info_unless_explicit(self, caplog):
        wf = build("wf-tb-off", alerts_enabled=False, traceback=False)
        with capture(wf, caplog):
            try:
                raise RuntimeError("boom")
            except RuntimeError:
                wf.critical("sin traceback")
                wf.critical("con traceback explícito", exc_info=True)

        crits = [r for r in caplog.records if r.levelname == "CRITICAL"]
        assert not crits[0].exc_info
        assert isinstance(crits[1].exc_info, tuple)

    def test_explicit_exc_info_false_overrides_traceback_true(self, caplog):
        wf = build("wf-exc-override", alerts_enabled=False, traceback=True)
        with capture(wf, caplog):
            try:
                raise RuntimeError("boom")
            except RuntimeError:
                wf.critical("sin traceback explícito", exc_info=False)

        assert not caplog.records[-1].exc_info

    @pytest.mark.parametrize(
        "raw_msg,expected_body",
        [
            (
                'Unexpected error: 401\nTraceback (most recent call last):\n  File "main.py", line 10\nValueError: 401',
                "Unexpected error: 401",
            ),
            (
                'Excepción inesperada: Error\nTraceback:\nTraceback (most recent call last):\n  File "a.py", line 1\nRuntimeError: x',
                "Excepción inesperada: Error",
            ),
            (
                'main | Error principal: boom\nTraceback (consola):\nTraceback (most recent call last):\n  File "a.py", line 1\nValueError: boom',
                "main | Error principal: boom",
            ),
            (
                'Traceback (most recent call last):\n  File "main.py", line 10\nValueError: bad token\n',
                "ValueError: bad token",
            ),
        ],
    )
    def test_send_alert_strips_embedded_tracebacks(
        self, raw_msg, expected_body, caplog, mocker
    ):
        post = mocker.patch("d2b_data.workflow_logger.requests.post")
        wf = build("wf-clean", webhook_url=WEBHOOK)
        with capture(wf, caplog):
            wf.critical(raw_msg)

        assert caplog.records[0].message == raw_msg
        assert post.call_args.kwargs["json"] == {"message": f"[wf-clean] {expected_body}"}

    def test_send_alert_truncates_long_messages(self, mocker):
        post = mocker.patch("d2b_data.workflow_logger.requests.post")
        wf = build("wf-cap", webhook_url=WEBHOOK, max_alert_length=50)
        wf.critical("X" * 120)

        sent = post.call_args.kwargs["json"]["message"]
        body = sent.removeprefix("[wf-cap] ")
        assert len(body) <= 50
        assert body.endswith("... (ver logs)")

    def test_max_alert_length_none_does_not_truncate(self, mocker):
        post = mocker.patch("d2b_data.workflow_logger.requests.post")
        wf = build("wf-nocap", webhook_url=WEBHOOK, max_alert_length=None)
        long_msg = "Y" * 1500
        wf.critical(long_msg)

        assert post.call_args.kwargs["json"] == {"message": f"[wf-nocap] {long_msg}"}

    def test_sanitize_alert_message_none_traceback_fallback(self):
        assert "Error inesperado" in sanitize_alert_message("Traceback (most recent call last):\nNoneType: None\n")
        assert sanitize_alert_message('\n  File "a.py", line 1, in main\nKeyError: "x"') == 'KeyError: "x"'
        assert "Error inesperado" in sanitize_alert_message('\n  File "a.py", line 1, in main\nNoneType: None')
        assert sanitize_alert_message("ABCDEFG", max_length=4) == "ABCD"

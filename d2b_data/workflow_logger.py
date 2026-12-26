import json
import logging
import os
import warnings
from typing import Any, Optional

import requests

from d2b_data.redaction import redact_secrets, register_secret


def _is_cloud_run_env() -> bool:
    """Detecta ejecución en Cloud Run, Cloud Run Functions o Cloud Run Jobs."""
    override = os.getenv("D2B_STRUCTURED_LOGS")
    if override is not None:
        normalized = override.strip().lower()
        if normalized in ("1", "true", "yes"):
            return True
        if normalized in ("0", "false", "no"):
            return False
    return bool(
        os.getenv("K_SERVICE")
        or os.getenv("FUNCTION_TARGET")
        or os.getenv("CLOUD_RUN_JOB")
    )


class _RedactingFormatter(logging.Formatter):
    """Formateador que sanitiza mensajes y emite JSON de una línea en Cloud Run."""

    def __init__(
        self,
        fmt: str,
        datefmt: str,
        webhook_url: Optional[str] = None,
        structured: bool = False,
    ) -> None:
        super().__init__(fmt=fmt, datefmt=datefmt)
        self._webhook_url = webhook_url
        self._structured = structured

    def format(self, record: logging.LogRecord) -> str:
        # Clona exc_text temporal para no cachear texto sin redactar en el LogRecord.
        saved_exc_text = record.exc_text
        try:
            formatted = redact_secrets(
                super().format(record), extra_secrets=(self._webhook_url,)
            )
        finally:
            record.exc_text = saved_exc_text

        if not self._structured:
            return formatted

        payload: dict[str, Any] = {
            "severity": record.levelname,
            "message": formatted,
            "workflow_name": record.name,
            "logger": "WorkflowLogger",
        }
        extra_fields = getattr(record, "json_fields", None)
        if isinstance(extra_fields, dict):
            for key, value in extra_fields.items():
                if key not in payload and value is not None:
                    payload[key] = (
                        redact_secrets(value, extra_secrets=(self._webhook_url,))
                        if isinstance(value, str)
                        else value
                    )
        return json.dumps(payload, ensure_ascii=False, default=str)


def resolve_logger(logger: Any, verbose_logger: Any, owner: str) -> Any:
    """Elige el logger entre el parámetro nuevo y el alias obsoleto.

    Las clases de d2b_data recibían el logger como `verbose_logger`; ahora el
    parámetro se llama `logger`. Mientras haya funciones que usen el nombre
    antiguo se acepta, pero se avisa con un DeprecationWarning.

    Args:
        logger: Valor del parámetro `logger`.
        verbose_logger: Valor del parámetro obsoleto `verbose_logger`.
        owner: Nombre de la clase o función, para el mensaje del aviso.

    Returns:
        `logger` si viene; si no, `verbose_logger`; None si no viene ninguno.
    """
    if verbose_logger is None:
        return logger
    warnings.warn(
        f"{owner}: el parámetro 'verbose_logger' está obsoleto, usa 'logger'",
        DeprecationWarning,
        stacklevel=3,
    )
    return logger if logger is not None else verbose_logger


class WorkflowLogger:
    """
    Centralized logger for workflow execution.

    Wraps Python's built-in logging module and provides optional
    webhook-based notifications for critical events.

    Features:
        - Standard logging (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        - Workflow context in log messages
        - Configurable console output
        - Optional webhook alerts for critical failures
        - Runtime enable/disable of logging and alerts

    Intended for ETL pipelines, Cloud Run services, scheduled jobs,
    and other automated workflows.
    """

    def __init__(
        self,
        workflow_name: str = "unknown",
        active: bool = True,
        alerts_enabled: bool = True,
        webhook_url: Optional[str] = None,
        level: int = logging.INFO,
        structured: Optional[bool] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        self.workflow_name = workflow_name
        self.active = active
        self.alerts_enabled = alerts_enabled
        self.webhook_url = webhook_url.strip() if isinstance(webhook_url, str) else webhook_url
        self.structured = _is_cloud_run_env() if structured is None else bool(structured)
        self._context: dict[str, Any] = (
            {k: v for k, v in context.items() if v is not None}
            if isinstance(context, dict)
            else {}
        )
        if self.webhook_url:
            register_secret(self.webhook_url)

        # Logger privado, fuera del registro global de logging. Con
        # getLogger(name) todas las instancias con el mismo nombre compartían
        # un único objeto, y en Cloud Run (instancias tibias) un request
        # heredaba el nombre que set_workflow_name dejó el request anterior.
        self.logger = logging.Logger(workflow_name)
        self.logger.setLevel(level)
        self.logger.propagate = False

        self._configure_console_handler(level)

    def _configure_console_handler(self, level: int) -> None:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)

        formatter = _RedactingFormatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            webhook_url=self.webhook_url,
            structured=self.structured,
        )

        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

    def set_context(self, **fields: Any) -> None:
        """Define o limpia campos estructurados persistentes en esta instancia."""
        for key, value in fields.items():
            if value is None:
                self._context.pop(key, None)
            else:
                self._context[key] = value

    def _extra_kwargs(
        self, extra: Optional[dict[str, Any]]
    ) -> dict[str, Any]:
        if not self._context and not extra:
            return {}
        merged = dict(self._context)
        if isinstance(extra, dict):
            for key, value in extra.items():
                if value is None:
                    merged.pop(key, None)
                else:
                    merged[key] = value
        return {"extra": {"json_fields": merged}} if merged else {}

    def set_workflow_name(self, workflow_name: str) -> None:
        """Cambia el nombre del workflow durante la ejecución.

        Afecta solo a esta instancia: el logger es privado, así que otros
        WorkflowLogger con el mismo nombre inicial no ven el cambio.

        Args:
            workflow_name: Nuevo nombre, usado en los logs y en las alertas.
        """
        self.workflow_name = workflow_name
        self.logger.name = workflow_name

    def log(
        self,
        message: str,
        *,
        extra: Optional[dict[str, Any]] = None,
    ) -> None:
        """Registra un mensaje informativo; alias de info().

        Existe para que WorkflowLogger reemplace a Verbose sin cambiar las
        clases de d2b_data que llaman a `verbose.log(...)`.

        Args:
            message: Texto a registrar.
            extra: Campos estructurados opcionales para jsonPayload.
        """
        self.info(message, extra=extra)

    def debug(
        self,
        message: str,
        *,
        extra: Optional[dict[str, Any]] = None,
    ) -> None:
        if self.active:
            self.logger.debug(
                redact_secrets(message, extra_secrets=(self.webhook_url,)),
                **self._extra_kwargs(extra),
            )

    def info(
        self,
        message: str,
        *,
        extra: Optional[dict[str, Any]] = None,
    ) -> None:
        if self.active:
            self.logger.info(
                redact_secrets(message, extra_secrets=(self.webhook_url,)),
                **self._extra_kwargs(extra),
            )

    def warning(
        self,
        message: str,
        *,
        extra: Optional[dict[str, Any]] = None,
    ) -> None:
        if self.active:
            self.logger.warning(
                redact_secrets(message, extra_secrets=(self.webhook_url,)),
                **self._extra_kwargs(extra),
            )

    def error(
        self,
        message: str,
        *,
        exc_info: bool = False,
        extra: Optional[dict[str, Any]] = None,
    ) -> None:
        if self.active:
            self.logger.error(
                redact_secrets(message, extra_secrets=(self.webhook_url,)),
                exc_info=exc_info,
                **self._extra_kwargs(extra),
            )

    def critical(
        self,
        message: str,
        *,
        exc_info: bool = False,
        send_alert: bool = True,
        current_workflow_name: Optional[str] = None,
        extra: Optional[dict[str, Any]] = None,
    ) -> None:
        """Registra un error crítico y, si corresponde, envía la alerta.

        Args:
            message: Texto del error.
            exc_info: Si es True, adjunta el traceback de la excepción activa.
            send_alert: Si es False, no envía la alerta en esta llamada.
            current_workflow_name: Nombre a usar en la alerta en vez del
                workflow_name de la instancia. Mantiene la firma de
                Verbose.critical para que las clases existentes funcionen.
            extra: Campos estructurados opcionales para jsonPayload.
        """
        safe_message = redact_secrets(message, extra_secrets=(self.webhook_url,))
        if self.active:
            self.logger.critical(
                safe_message,
                exc_info=exc_info,
                **self._extra_kwargs(extra),
            )

        if self.alerts_enabled and send_alert:
            self._send_alert(safe_message, current_workflow_name)

    def _send_alert(
        self, message: str, workflow_name: Optional[str] = None
    ) -> None:
        if not self.webhook_url:
            self.logger.warning(
                "No se envió la alerta: webhook_url no está configurado."
            )
            return

        safe_message = redact_secrets(message, extra_secrets=(self.webhook_url,))
        payload = {
            "message": f"[{workflow_name or self.workflow_name}] {safe_message}",
        }

        try:
            response = requests.post(
                self.webhook_url,
                json=payload,
                timeout=15,
            )
            response.raise_for_status()

            if self.active:
                self.logger.info("Alerta crítica enviada correctamente.")

        except requests.RequestException as error:
            self.logger.error(
                "No se pudo enviar la alerta crítica: %s",
                redact_secrets(error, extra_secrets=(self.webhook_url,)),
                exc_info=True,
            )

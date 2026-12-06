import logging
import re
import sys
import warnings
from typing import Any

import requests

DEFAULT_MAX_ALERT_LENGTH = 1000
_TRUNCATION_SUFFIX = "... (ver logs)"
_TRACEBACK_HEADER_RE = re.compile(
    r"^(?:Traceback(?:\s*\([^)]*\))?:|File \"[^\"]+\", line \d+, in )"
)
_TRACEBACK_SPLIT_RE = re.compile(
    r"(?:\r?\n)+\s*(?:Traceback(?:\s*\([^)]*\))?:|File \"[^\"]+\", line \d+, in )[\s\S]*$"
)


def sanitize_alert_message(
    message: str, max_length: int | None = DEFAULT_MAX_ALERT_LENGTH
) -> str:
    """Elimina bloques de traceback y limita el largo del texto enviado al webhook."""
    text = str(message)
    match = re.match(r"^(\[[^\]]+\]\s*)?([\s\S]*)$", text)
    prefix = match.group(1) or "" if match else ""
    body = match.group(2) if match else text

    if _TRACEBACK_HEADER_RE.match(body.lstrip()):
        non_empty = [line.strip() for line in body.splitlines() if line.strip()]
        last_line = non_empty[-1] if non_empty else ""
        if not last_line or last_line == "NoneType: None":
            last_line = "Error inesperado (ver traceback en Cloud Logging)"
        clean = f"{prefix}{last_line}"
    else:
        cleaned_body = _TRACEBACK_SPLIT_RE.sub("", body).rstrip()
        if not cleaned_body:
            non_empty = [line.strip() for line in body.splitlines() if line.strip()]
            last_line = non_empty[-1] if non_empty else ""
            if not last_line or last_line == "NoneType: None":
                last_line = "Error inesperado (ver traceback en Cloud Logging)"
            clean = f"{prefix}{last_line}"
        else:
            clean = f"{prefix}{cleaned_body}"

    if max_length is not None and len(clean) > max_length:
        if max_length <= len(_TRUNCATION_SUFFIX):
            return clean[:max_length]
        return clean[: max_length - len(_TRUNCATION_SUFFIX)].rstrip() + _TRUNCATION_SUFFIX

    return clean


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
        webhook_url: str | None = None,
        level: int = logging.INFO,
        traceback: bool = True,
        max_alert_length: int | None = DEFAULT_MAX_ALERT_LENGTH,
    ) -> None:
        self.workflow_name = workflow_name
        self.active = active
        self.alerts_enabled = alerts_enabled
        self.webhook_url = webhook_url
        self.traceback = traceback
        self.max_alert_length = max_alert_length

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

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

    def set_workflow_name(self, workflow_name: str) -> None:
        """Cambia el nombre del workflow durante la ejecución.

        Afecta solo a esta instancia: el logger es privado, así que otros
        WorkflowLogger con el mismo nombre inicial no ven el cambio.

        Args:
            workflow_name: Nuevo nombre, usado en los logs y en las alertas.
        """
        self.workflow_name = workflow_name
        self.logger.name = workflow_name

    def log(self, message: str) -> None:
        """Registra un mensaje informativo; alias de info().

        Existe para que WorkflowLogger reemplace a Verbose sin cambiar las
        clases de d2b_data que llaman a `verbose.log(...)`.

        Args:
            message: Texto a registrar.
        """
        self.info(message)

    def debug(self, message: str) -> None:
        if self.active:
            self.logger.debug(message)

    def info(self, message: str) -> None:
        if self.active:
            self.logger.info(message)

    def warning(self, message: str) -> None:
        if self.active:
            self.logger.warning(message)

    def _resolve_exc_info(self, exc_info: bool | None) -> bool:
        """Adjunta traceback solo si fue pedido o si hay una excepción activa."""
        if exc_info is not None:
            return exc_info
        return bool(self.traceback and sys.exc_info()[0] is not None)

    def error(
        self,
        message: str,
        *,
        exc_info: bool | None = None,
    ) -> None:
        if self.active:
            self.logger.error(message, exc_info=self._resolve_exc_info(exc_info))

    def critical(
        self,
        message: str,
        *,
        exc_info: bool | None = None,
        send_alert: bool = True,
        current_workflow_name: str | None = None,
    ) -> None:
        """Registra un error crítico y, si corresponde, envía la alerta.

        Args:
            message: Texto del error.
            exc_info: Si es True, adjunta el traceback de la excepción activa.
                Si es None, sigue la configuración `self.traceback` cuando
                existe una excepción activa en el contexto.
            send_alert: Si es False, no envía la alerta en esta llamada.
            current_workflow_name: Nombre a usar en la alerta en vez del
                workflow_name de la instancia. Mantiene la firma de
                Verbose.critical para que las clases existentes funcionen.
        """
        if self.active:
            self.logger.critical(message, exc_info=self._resolve_exc_info(exc_info))

        if self.alerts_enabled and send_alert:
            self._send_alert(message, current_workflow_name)

    def _send_alert(
        self, message: str, workflow_name: str | None = None
    ) -> None:
        if not self.webhook_url:
            self.logger.warning(
                "No se envió la alerta: webhook_url no está configurado."
            )
            return

        clean_message = sanitize_alert_message(
            message, max_length=self.max_alert_length
        )
        payload = {
            "message": f"[{workflow_name or self.workflow_name}] {clean_message}",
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
                error,
                exc_info=True,
            )

"""
Logging setup for the backend process (plan step 1.3).

Called once from ``app.main``. Modules only create their own logger with
``logging.getLogger(__name__)``; they never configure handlers themselves.
Messages keep their old ``print`` text and prefixes (``[AlphaSQL performance]``
and so on), and still go to stdout, so existing log greps keep working.
"""

import logging
import sys

_APP_LOGGER_NAME = "app"


def configure_logging(level: int = logging.INFO) -> None:
    app_logger = logging.getLogger(_APP_LOGGER_NAME)

    if app_logger.handlers:
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    app_logger.addHandler(handler)
    app_logger.setLevel(level)

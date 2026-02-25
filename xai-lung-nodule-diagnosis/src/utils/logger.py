"""
logger.py
=========
Shared logging utility for the project.
Writes to both the console (INFO level) and a rotating log file.

Usage:
    from src.utils.logger import get_logger
    log = get_logger(__name__)
    log.info("Training started")
"""

import logging
import os
from logging.handlers import RotatingFileHandler

from src.utils.config import OUTPUTS_DIR


def get_logger(name: str = "xai_lung", log_file: str = "project.log") -> logging.Logger:
    """
    Create and return a logger that writes to both console and a rotating log file.

    Parameters
    ----------
    name     : Module/logger name (use __name__ for best practice).
    log_file : Log file name; stored inside OUTPUTS_DIR.

    Returns
    -------
    logging.Logger instance.
    """
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers when module is imported multiple times
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    # ── Console Handler ────────────────────────────────────────────────────
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    ))

    # ── File Handler (5 MB max, 3 backups) ────────────────────────────────
    fh = RotatingFileHandler(
        os.path.join(OUTPUTS_DIR, log_file),
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(name)s (%(filename)s:%(lineno)d) — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))

    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger

import importlib
import sys
import os

py_logging = importlib.import_module('logging')

def _close_handlers(logger):
    """Close and detach existing handlers so logger setup stays idempotent."""
    for existing in list(logger.handlers):
        existing.flush()
        existing.close()
        logger.removeHandler(existing)


def _purge_log_files(log_dir):
    """Delete stale log files so each run starts from a clean slate."""
    if not log_dir or not os.path.isdir(log_dir):
        return
    for name in os.listdir(log_dir):
        if name.lower().endswith('.log'):
            try:
                os.remove(os.path.join(log_dir, name))
            except PermissionError:
                # Windows can briefly keep a file handle after a prior run.
                # The new FileHandler below still truncates the target log.
                pass


def setup_logger(name='semflow', log_file='results/logs/semflow.log', level=py_logging.INFO):
    """Set up a fresh console/file logger without stale or versioned log files."""
    log_file = os.path.abspath(log_file)

    # Ensure log directory exists
    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    logger = py_logging.getLogger(name)
    _close_handlers(logger)
    _purge_log_files(log_dir)
    logger.setLevel(level)
    logger.propagate = False

    formatter = py_logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Stream handler (Console)
    handler = py_logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    # File handler — mode='w' always creates a fresh log (no versioning / appending)
    file_handler = py_logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setFormatter(formatter)

    logger.addHandler(handler)
    logger.addHandler(file_handler)

    return logger

import logging
import os
from datetime import datetime

from src.config.settings import LOGS_DIR

def setup_logging(name="he_pipeline", level=logging.INFO):
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setLevel(level)
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        os.makedirs(LOGS_DIR, exist_ok=True)
        log_filename = os.path.join(LOGS_DIR, f"{datetime.now().strftime("%Y%m%d_%H%M%S")}_{name}.log")
        fh = logging.FileHandler(log_filename)
        fh.setLevel(level)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


if __name__ == '__main__':
    logger = setup_logging()
    logger.info("This is an info message.")
    logger.warning("This is a warning message.")
    logger.error("This is an error message.")

    logger_debug = setup_logging(name="he_debug", level=logging.DEBUG)
    logger_debug.debug("This is a debug message from a different logger.")


"""
Logging configuration for MoodTunes application.
"""
import logging
import logging.config
from config import LOGGING_CONFIG

def setup_logger(name: str = "moodtunes") -> logging.Logger:
    """
    Set up and configure logger for the application.

    Args:
        name: Name of the logger

    Returns:
        Configured logger instance
    """
    logging.config.dictConfig(LOGGING_CONFIG)
    logger = logging.getLogger(name)

    # Prevent duplicate handlers if logger already exists
    if not logger.handlers:
        # Add a console handler if not already present
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger

# Global logger instance
logger = setup_logger()

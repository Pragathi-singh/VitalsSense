"""Logging configuration module"""
import logging
import logging.handlers
from pathlib import Path
from src.config_loader import config


class LoggerFactory:
    """Factory for creating configured loggers"""
    
    _initialized = False
    
    @classmethod
    def setup_logging(cls):
        """Setup root logger configuration"""
        if cls._initialized:
            return
        
        log_dir = Path(config.get("output.logs_path", "logs"))
        log_dir.mkdir(parents=True, exist_ok=True)
        
        log_level = config.get("logging.level", "INFO")
        log_format = config.get("logging.format")
        log_file = config.get("logging.file", "logs/system.log")
        
        # Root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(getattr(logging, log_level))
        
        # File handler
        fh = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=10*1024*1024,  # 10MB
            backupCount=5
        )
        fh.setLevel(getattr(logging, log_level))
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(getattr(logging, log_level))
        
        # Formatter
        formatter = logging.Formatter(log_format)
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        root_logger.addHandler(fh)
        root_logger.addHandler(ch)
        
        cls._initialized = True
    
    @classmethod
    def get_logger(cls, name: str) -> logging.Logger:
        """Get logger with given name"""
        if not cls._initialized:
            cls.setup_logging()
        return logging.getLogger(name)


# Setup logging on module import
LoggerFactory.setup_logging()


def get_logger(name: str) -> logging.Logger:
    """Convenience function to get logger"""
    return LoggerFactory.get_logger(name)

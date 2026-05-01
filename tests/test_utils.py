"""Tests for utility functions."""
import logging
import pytest

from src.utils import setup_logger


class TestSetupLogger:
    def test_returns_logger_instance(self):
        logger = setup_logger("test_module")
        assert isinstance(logger, logging.Logger)

    def test_logger_name(self):
        logger = setup_logger("my.module")
        assert logger.name == "my.module"

    def test_custom_level_applied(self):
        logger = setup_logger("debug_module", level=logging.DEBUG)
        assert logger.level == logging.DEBUG

    def test_handler_added(self):
        logger = setup_logger("handler_test_unique_xyz")
        assert len(logger.handlers) >= 1

    def test_duplicate_call_no_duplicate_handlers(self):
        logger1 = setup_logger("dedup_test_xyz")
        handler_count = len(logger1.handlers)
        logger2 = setup_logger("dedup_test_xyz")
        assert len(logger2.handlers) == handler_count

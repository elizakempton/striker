"""Tests for striker.log, the module all messages go through."""
import importlib
import logging

import pytest

import conftest
import striker
from striker.rt import fast_transit as ft
from striker.utils import log
from striker import spectra


def test_set_level_takes_names_and_ints():
    """Checks set_level accepts level names and ints, and returns the old."""
    logger = logging.getLogger('striker')
    previous = log.set_level('warning')
    try:
        assert logger.level == logging.WARNING
        assert log.set_level(logging.DEBUG) == logging.WARNING
        assert logger.level == logging.DEBUG
        assert striker.set_log_level is log.set_level
    finally:
        log.set_level(previous)
    for bad in ('LOUD', None, True, 2.5, -5, 10**9):
        with pytest.raises(ValueError, match='level'):
            log.set_level(bad)


def test_at_level_restores_the_level():
    """Checks at_level acts inside the block only, even on error.

    Raising the level doesn't touch the logger (a contextvar filter does
    it); lowering it lowers the logger while the block runs.
    """
    logger = logging.getLogger('striker')
    before = logger.level
    probe = log.get_logger('test_at_level')
    with log.at_level('ERROR'):
        assert logger.level == before
        assert not log._STATE.passes(logging.WARNING)  # pylint: disable=protected-access
    assert logger.level == before
    with pytest.raises(RuntimeError):
        with log.at_level('DEBUG'):
            assert probe.isEnabledFor(logging.DEBUG)
            raise RuntimeError
    assert logger.level == before


def test_module_warnings_reach_caplog(caplog):
    """Checks a module's warning propagates (to pytest's root handler)."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        ft.fine_lon(50.0)
    (record,) = caplog.records
    assert record.name == 'striker.rt.fast_transit'
    assert record.levelno == logging.WARNING
    assert 'does not divide 360' in record.getMessage()
    caplog.clear()
    with log.at_level('ERROR'):
        ft.fine_lon(50.0)
    assert not caplog.records


def test_warn_once():
    """Checks warn_once shows a message once, until reset_once."""
    logger = log.get_logger('test_warn_once')
    assert logger.name == 'striker.test_warn_once'
    seen = []
    handler = logging.Handler()
    handler.emit = seen.append
    logger.addHandler(handler)
    try:
        with log.at_level('ERROR'):  # Not shown, so not used up.
            log.warn_once(logger, 'x = %d', 1)
        for _ in range(2):
            log.warn_once(logger, 'x = %d', 1)
        log.warn_once(logger, 'x = %d', 2)
        log.reset_once()
        log.warn_once(logger, 'x = %d', 1)
    finally:
        logger.removeHandler(handler)
    assert [r.getMessage() for r in seen] == ['x = 1', 'x = 2', 'x = 1']


def test_default_handler_format_and_no_duplicates():
    """Checks the stderr handler's format, and that re-imports add none."""
    logger = logging.getLogger('striker')
    importlib.reload(log)
    importlib.reload(log)
    (handler,) = logger.handlers
    fmt = handler.formatter.format
    info = logging.LogRecord('striker.x', logging.INFO, '', 0, 'a\nb', None,
                             None)
    assert fmt(info) == '[striker] a\n[striker] b'
    warn = logging.LogRecord('striker.x', logging.WARNING, '', 0, 'c', None,
                             None)
    assert fmt(warn) == '[striker] warning: c'
    # Quiet while the root logger has handlers (as under pytest).
    assert logging.getLogger().handlers and not handler.filter(warn)


def test_verbose_controls_the_info_message(atm, low, caplog):
    """Checks transmission's timing line is logged with verbose=True only."""

    def infos():
        """The INFO records so far (warnings about the inputs aside)."""
        return [r for r in caplog.records if r.levelno == logging.INFO]

    with caplog.at_level(logging.INFO, logger='striker'):
        spectra.transmission(atm, low, conftest.R_STAR, verbose=False)
        assert not infos()
        spectra.transmission(atm, low, conftest.R_STAR, verbose=True)
    (record,) = infos()
    assert 'wavelengths' in record.getMessage()


def test_warn_once_key_merges_changing_messages(caplog):
    """Checks warn_once(key=) shows a message with changing numbers once."""
    logger = log.get_logger('striker.test_key')
    with caplog.at_level(logging.WARNING, logger='striker'):
        log.warn_once(logger, 'n = %d', 1, key='n')
        log.warn_once(logger, 'n = %d', 2, key='n')
    assert [r.getMessage() for r in caplog.records] == ['n = 1']

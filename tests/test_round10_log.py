"""Round 10 (logging): at_level / quiet per context, warn_once keys, handlers.

The level reproducers follow the red team's p2_levels.py (cases A-F).
"""
import asyncio
import contextlib
import io
import logging
import threading

import numpy as np
import pytest

import analytic_emission as ae
from striker import spectra
from striker.rt import emission as emission_lib
from striker.utils import log

S = logging.getLogger('striker')


@pytest.fixture(autouse=True)
def _restore_level():
    before = S.level
    yield
    S.setLevel(before)


class _Catch(logging.Handler):
    """Collects the messages that reach it."""

    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def messages(self):
        return [r.getMessage() for r in self.records]


@contextlib.contextmanager
def _caught(logger=S):
    h = _Catch()
    logger.addHandler(h)
    try:
        yield h
    finally:
        logger.removeHandler(h)


def _quiet_in_thread():
    """Starts a thread inside emission's quiet block; returns (release,
    join)."""
    entered, release = threading.Event(), threading.Event()

    def run():
        with emission_lib._quiet():  # pylint: disable=protected-access
            entered.set()
            release.wait()

    t = threading.Thread(target=run)
    t.start()
    entered.wait()

    def finish():
        release.set()
        t.join()

    return finish


def test_quiet_and_at_level_interleaved_across_threads_leave_no_trace():
    """Cases A and B: the level ends as it began, whatever the order."""
    log.set_level('INFO')
    finish = _quiet_in_thread()
    cm = log.at_level('DEBUG')
    cm.__enter__()  # pylint: disable=unnecessary-dunder-call
    finish()
    cm.__exit__(None, None, None)
    assert S.level == logging.INFO
    cm = log.at_level('WARNING')
    cm.__enter__()  # pylint: disable=unnecessary-dunder-call
    finish = _quiet_in_thread()
    cm.__exit__(None, None, None)
    finish()
    assert S.level == logging.INFO


def test_set_level_during_another_threads_quiet_sticks():
    """Case C: the user's set_level isn't undone when the quiet ends."""
    log.set_level('INFO')
    finish = _quiet_in_thread()
    log.set_level('WARNING')
    finish()
    assert S.level == logging.WARNING


def test_other_threads_warnings_get_through_a_quiet():
    """Case E (LG-2): quiet hides only its own thread's messages."""
    finish = _quiet_in_thread()
    try:
        with _caught() as h:
            t = threading.Thread(
                target=lambda: log.get_logger('probe').warning('UNRELATED'))
            t.start()
            t.join()
    finally:
        finish()
    assert h.messages() == ['UNRELATED']


def test_quiet_hides_its_own_thread_below_error_but_keeps_budget_tags():
    probe = log.get_logger('probe_quiet')
    with _caught() as h:
        with emission_lib._quiet():  # pylint: disable=protected-access
            probe.warning('hidden')
            probe.warning('budget note', extra={'striker_tag': 'budget'})
            probe.error('shown')
        probe.warning('after')
    assert h.messages() == ['budget note', 'shown', 'after']


def test_asyncio_tasks_interleaving_at_level():
    """Case F: two tasks' at_level blocks, exited out of order."""
    log.set_level('INFO')
    seen = {}

    async def task(level, name, first, second):
        with log.at_level(level):
            first.set()
            await second.wait()
            seen[name] = log._STATE.passes(logging.INFO)  # pylint: disable=protected-access

    async def main():
        e1, e2, go1, go2 = (asyncio.Event() for _ in range(4))
        t1 = asyncio.create_task(task('ERROR', 'error', e1, go1))
        await e1.wait()
        t2 = asyncio.create_task(task('DEBUG', 'debug', e2, go2))
        await e2.wait()
        go1.set()
        await t1
        go2.set()
        await t2

    asyncio.run(main())
    assert S.level == logging.INFO
    # Each task saw its own level, not the other's.
    assert seen == {'error': False, 'debug': True}


def test_lowered_level_doesnt_leak_to_other_threads():
    """While one thread is in at_level('DEBUG'), another stays at INFO."""
    log.set_level('INFO')
    probe = log.get_logger('probe_lower')
    inside, done = threading.Event(), threading.Event()

    def run():
        with log.at_level('DEBUG'):
            inside.set()
            done.wait()

    t = threading.Thread(target=run)
    t.start()
    inside.wait()
    try:
        with _caught() as h:
            probe.debug('other thread debug')
            probe.info('other thread info')
    finally:
        done.set()
        t.join()
    assert h.messages() == ['other thread info']


def test_emission_shows_its_own_budget_warnings():
    """LG-3: the internal model's budget warnings aren't quieted."""
    lam = np.logspace(np.log10(1e-6), np.log10(5e-6), 20)
    opac = ae.opacity_table(8.7e-30, lam)
    atm = ae.atmosphere(8, 16, 24, lambda la, lo, z: 1200.0 + 0 * la, 4e6)
    emission_lib.clear_model_cache()
    with _caught() as h:
        spectra.emission(atm, opac, ae.R_STAR, 5000.0, verbose=False,
                         doppler=True, rotation_period_days=0.05,
                         max_memory_gb=0.106)
    emission_lib.clear_model_cache()
    text = ' | '.join(h.messages())
    assert 'max_memory_gb' in text, text


def test_verbose_false_logs_no_info():
    """LG-4: no INFO line per call with verbose=False (Doppler trim)."""
    lam = np.logspace(np.log10(1e-6), np.log10(5e-6), 40)
    opac = ae.opacity_table(8.7e-30, lam)
    atm = ae.atmosphere(8, 16, 20, lambda la, lo, z: 1200.0 + 0 * la, 4e6)
    with log.at_level('INFO'), _caught() as h:
        spectra.transmission(atm, opac, ae.R_STAR, doppler=True,
                             rotation_period_days=1.0, verbose=False)
    assert not [r for r in h.records if r.levelno < logging.WARNING]


def test_once_keys_rewarn_when_worse_and_the_registry_is_capped(monkeypatch):
    """LG-5: a materially worse case warns again; the registry is an LRU."""
    probe = log.get_logger('probe_once')
    with _caught(probe) as h:
        for n in (3, 5, 9, 40, 41, 900):
            log.warn_once(probe, 'thick at %d', n,
                          key=('thick', log.magnitude(n, 4.0)))
    assert h.messages() == ['thick at 3', 'thick at 5', 'thick at 40',
                            'thick at 900']
    monkeypatch.setattr(log, 'ONCE_CAPACITY', 10)
    for i in range(100):
        log.warn_once(probe, 'n = %d', i)
    assert len(log._STATE.once) <= 10  # pylint: disable=protected-access


def test_root_level_is_respected_until_set_level(monkeypatch):
    """LG-6: basicConfig(level=WARNING) hides striker's INFO lines."""
    root = logging.getLogger()
    probe = log.get_logger('probe_root')
    monkeypatch.setattr(root, 'level', logging.WARNING)
    S.setLevel(log.AUTO_INFO)
    with _caught(root) as h:
        probe.info('hidden by the root level')
        probe.warning('shown')
        log.set_level('INFO')  # The user asks for INFO explicitly.
        probe.info('shown too')
    assert h.messages() == ['shown', 'shown too']


def test_warn_once_names_its_caller_and_keeps_args():
    """LG-7: funcName / pathname are the caller's; msg and args kept."""
    probe = log.get_logger('probe_caller')

    def caller():
        log.warn_once(probe, 'x = %d', 7)

    with _caught(probe) as h:
        caller()
    (rec,) = h.records
    assert rec.funcName == 'caller'
    assert rec.pathname.endswith('test_round10_log.py')
    assert (rec.msg, rec.args) == ('x = %d', (7,))


def test_bad_format_args_dont_raise():
    """LG-11: a placeholder mismatch, or a dict argument, doesn't raise."""
    probe = log.get_logger('probe_fmt')
    probe.propagate = False  # (pytest's own handler fails a bad record)
    try:
        with _caught(probe) as h, contextlib.redirect_stderr(io.StringIO()):
            log.warn_once(probe, 'two %s %s', 1)
            log.warn_once(probe, 'named %(a)s', {'a': 1})
    finally:
        probe.propagate = True
    assert len(h.records) == 2
    assert h.records[-1].getMessage() == 'named 1'


def test_default_handler_uses_the_current_stderr_and_yields():
    """LG-8 / LG-9: stderr looked up at emit time; quiet beside a user
    handler; loud when 'striker' doesn't propagate."""
    (handler,) = [h for h in S.handlers if getattr(h, '_striker_default',
                                                   False)]
    rec = logging.LogRecord('striker.x', logging.WARNING, '', 0, 'hi', None,
                            None)
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        handler.emit(rec)
    assert buf.getvalue() == '[striker] warning: hi\n'
    # Under pytest the root logger has handlers: quiet while propagating...
    assert not handler.filter(rec)
    S.propagate = False
    try:
        # ...but not when 'striker' doesn't propagate to them,
        assert handler.filter(rec)
        with _caught():
            # nor beside the user's own handler on 'striker'.
            assert not handler.filter(rec)
    finally:
        S.propagate = True

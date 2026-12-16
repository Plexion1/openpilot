import subprocess
from unittest import mock

import pytest

from openpilot.common.hardware.comma import modem as m


class Clock:
  def __init__(self):
    self.now = 1000.0

  def monotonic(self):
    return self.now

  def sleep(self, seconds):
    self.now += seconds


def _parked(params=None):
  params = {"IsOffroad": "1", **(params or {})}
  modem = m.Modem()
  modem._read_param = lambda key: params.get(key, "")
  return modem, params


# taking the AT port

@pytest.mark.parametrize("initializing, wait, expected", [
  (False, None, 0.0),
  (True, None, m.INIT_LOCK_WAIT),
  (False, 7.0, 7.0),
])
def test_only_initialization_waits_for_the_at_port(initializing, wait, expected):
  modem = m.Modem()
  modem._initializing = initializing
  with mock.patch.object(m.os, 'open', return_value=99), mock.patch.object(m.os, 'close') as close, \
       mock.patch.object(m, '_lock', return_value=False) as lock, mock.patch.object(m, '_serial_port') as port:
    assert modem._at("AT+CGMI", wait=wait) == []
  lock.assert_called_once_with(99, expected)
  close.assert_called_once_with(99)
  port.assert_not_called()


def test_lock_retries_until_the_holder_lets_go():
  clock = Clock()
  with mock.patch.object(m.fcntl, 'flock', side_effect=[BlockingIOError, BlockingIOError, None]) as flock, \
       mock.patch.object(m.time, 'monotonic', clock.monotonic), mock.patch.object(m.time, 'sleep', clock.sleep):
    assert m._lock(5, 1.0)
  assert flock.call_count == 3


def test_lock_gives_up_after_its_wait():
  clock = Clock()
  with mock.patch.object(m.fcntl, 'flock', side_effect=BlockingIOError) as flock, \
       mock.patch.object(m.time, 'monotonic', clock.monotonic), mock.patch.object(m.time, 'sleep', clock.sleep):
    assert not m._lock(5, 0.0)
    assert flock.call_count == 1
    assert not m._lock(5, 1.0)
  assert clock.now >= 1001.0


def test_initialization_is_flagged_only_while_it_runs():
  modem = m.Modem()
  seen = []

  def initialize():
    seen.append(modem._initializing)
    raise RuntimeError("AT port went away")

  with mock.patch.object(m.glob, 'glob', return_value=['/dev/ttyUSB2']), \
       mock.patch.object(modem, '_initialize', side_effect=initialize):
    with pytest.raises(RuntimeError):
      modem._do_initializing()
  assert seen == [True]
  assert not modem._initializing


def test_no_usb_nodes_is_not_flagged_as_initializing():
  modem = m.Modem()
  with mock.patch.object(m.glob, 'glob', return_value=[]), mock.patch.object(modem, '_initialize') as initialize:
    assert modem._do_initializing() == m.State.INITIALIZING
  initialize.assert_not_called()


# resetting a modem that stays offline

def test_parked_without_data_resets_with_a_doubling_wait():
  clock = Clock()
  modem, _ = _parked()
  with mock.patch.object(m.time, 'monotonic', clock.monotonic), mock.patch.object(modem, '_reset_modem') as reset:
    resets = []
    for _ in range(4):
      start = clock.now
      assert not modem._check_offline()  # starts the wait
      clock.now = start + modem._reset_after - 0.1
      assert not modem._check_offline()
      clock.now = start + modem._reset_after
      waited = modem._reset_after
      assert modem._check_offline()
      resets.append(waited)
  assert resets == [300.0, 600.0, 1200.0, 2400.0]
  assert reset.call_count == 4
  assert modem._reset_after == m.OFFLINE_RESET_MAX


def test_wait_is_capped_at_an_hour():
  clock = Clock()
  modem, _ = _parked()
  modem._reset_after = m.OFFLINE_RESET_MAX
  with mock.patch.object(m.time, 'monotonic', clock.monotonic), mock.patch.object(modem, '_reset_modem'):
    modem._check_offline()
    clock.now += m.OFFLINE_RESET_MAX
    assert modem._check_offline()
  assert modem._reset_after == m.OFFLINE_RESET_MAX


def test_data_clears_the_wait_and_its_backoff():
  clock = Clock()
  modem, _ = _parked()
  modem._reset_after = 2400.0
  with mock.patch.object(m.time, 'monotonic', clock.monotonic), mock.patch.object(modem, '_reset_modem') as reset:
    modem._check_offline()
    clock.now += 2000
    modem.S["connected"] = True
    assert not modem._check_offline()
    modem.S["connected"] = False
    clock.now += 1000
    assert not modem._check_offline()  # a new wait starts here
    clock.now += m.OFFLINE_RESET_MIN
    assert modem._check_offline()
  reset.assert_called_once()


@pytest.mark.parametrize("params", [
  {"IsOffroad": "0"},       # driving: qcomgpsd reads the GPS off the modem
  {"IsOffroad": ""},        # manager hasn't said yet
  {"CellularDisabled": "1"},  # registered without data on purpose
])
def test_never_resets_while_driving_or_with_data_off(params):
  clock = Clock()
  modem, _ = _parked(params)
  with mock.patch.object(m.time, 'monotonic', clock.monotonic), mock.patch.object(modem, '_reset_modem') as reset:
    for _ in range(10):
      assert not modem._check_offline()
      clock.now += m.OFFLINE_RESET_MAX
  reset.assert_not_called()


def test_driving_restarts_the_wait():
  clock = Clock()
  modem, params = _parked()
  with mock.patch.object(m.time, 'monotonic', clock.monotonic), mock.patch.object(modem, '_reset_modem') as reset:
    modem._check_offline()
    clock.now += 250
    params["IsOffroad"] = "0"
    modem._check_offline()
    params["IsOffroad"] = "1"
    clock.now += 100
    assert not modem._check_offline()
    clock.now += m.OFFLINE_RESET_MIN - 1
    assert not modem._check_offline()
    clock.now += 1
    assert modem._check_offline()
  reset.assert_called_once()


# how the reset is done

def test_reset_over_at_when_the_modem_answers():
  clock = Clock()
  modem = m.Modem()
  links = iter([True, True, True, False])
  with mock.patch.object(m.os.path, 'exists', side_effect=lambda path: next(links) if path == m.AT_PORT else False), \
       mock.patch.object(m.time, 'sleep', clock.sleep), mock.patch.object(modem, '_ppp') as ppp, \
       mock.patch.object(modem, '_at', return_value=[]) as at, mock.patch.object(m.subprocess, 'run') as run:
    modem._reset_modem()
  ppp.kill.assert_called_once()
  ppp.cleanup_routes.assert_called_once()
  at.assert_called_once_with("AT+CFUN=1,1", wait=m.INIT_LOCK_WAIT)
  run.assert_not_called()


def test_a_modem_that_stays_on_usb_gets_its_pins_pulsed():
  clock = Clock()
  modem = m.Modem()
  with mock.patch.object(m.os.path, 'exists', return_value=True), mock.patch.object(m.time, 'sleep', clock.sleep), \
       mock.patch.object(modem, '_ppp'), mock.patch.object(modem, '_at', return_value=[]) as at, \
       mock.patch.object(m.subprocess, 'run') as run:
    modem._reset_modem()
  at.assert_called_once()
  assert clock.now - 1000.0 == pytest.approx(10.0)
  run.assert_called_once_with([m.LTE_SCRIPT, "start"], capture_output=True, timeout=m.LTE_SCRIPT_TIMEOUT)


def test_a_modem_off_usb_is_powered_on_without_at():
  modem = m.Modem()
  with mock.patch.object(m.os.path, 'exists', return_value=False), mock.patch.object(modem, '_ppp'), \
       mock.patch.object(modem, '_at') as at, mock.patch.object(m.subprocess, 'run') as run:
    modem._reset_modem()
  at.assert_not_called()
  run.assert_called_once_with([m.LTE_SCRIPT, "start"], capture_output=True, timeout=m.LTE_SCRIPT_TIMEOUT)


@pytest.mark.parametrize("failure", [
  FileNotFoundError(2, "No such file", m.LTE_SCRIPT),
  subprocess.TimeoutExpired([m.LTE_SCRIPT, "start"], m.LTE_SCRIPT_TIMEOUT),
])
def test_power_on_failures_are_logged_not_raised(failure):
  modem = m.Modem()
  with mock.patch.object(m.os.path, 'exists', return_value=False), mock.patch.object(modem, '_ppp'), \
       mock.patch.object(m.subprocess, 'run', side_effect=failure), mock.patch.object(m.cloudlog, 'error') as error:
    modem._reset_modem()
  error.assert_called_once()


def test_a_reset_sends_the_state_machine_back_through_disconnecting():
  modem = m.Modem()
  published = []
  checks = iter([False, True, False, False])

  def sleep(_):
    if len(published) >= 4:
      modem.running = False

  with mock.patch.object(modem, '_system_modem_service', return_value=None), \
       mock.patch.object(modem, '_publish_state', side_effect=lambda **kw: published.append(kw.get("state"))), \
       mock.patch.object(modem, '_ppp'), mock.patch.object(modem, '_check_iccid'), \
       mock.patch.object(modem, '_do_initializing', return_value=m.State.SEARCHING), \
       mock.patch.object(modem, '_do_searching', return_value=m.State.SEARCHING), \
       mock.patch.object(modem, '_do_disconnecting', return_value=m.State.INITIALIZING) as disconnecting, \
       mock.patch.object(modem, '_check_offline', side_effect=lambda: next(checks)), \
       mock.patch.object(m.time, 'sleep', side_effect=sleep):
    modem.run()
  assert published == ["INITIALIZING", "SEARCHING", "DISCONNECTING", "INITIALIZING"]
  disconnecting.assert_called_once()

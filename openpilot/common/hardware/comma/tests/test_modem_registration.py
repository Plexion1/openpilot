from unittest import mock

import pytest

from openpilot.common.hardware.comma.modem import Modem, State

PREFIXES = {"AT+CREG?": "+CREG:", "AT+CGREG?": "+CGREG:", "AT+CEREG?": "+CEREG:"}


def _modem(creg, cgreg, cereg, params=None):
  params = params or {}
  replies = {"AT+CREG?": creg, "AT+CGREG?": cgreg, "AT+CEREG?": cereg}
  m = Modem()
  m._read_param = lambda key: params.get(key, "")
  m._publish_state = lambda **kw: m.S.update(kw)
  m._atv = lambda cmd, pfx: replies.get(cmd) if PREFIXES.get(cmd) == pfx else None
  return m


@pytest.mark.parametrize("creg, cgreg, cereg, published", [
  ("2,2", "2,2", "2,5", "roaming"),  # LTE data only: the voice side keeps searching
  ("2,2", "2,0", "0,1", "home"),
  ("2,5", "2,5", "0,5", "roaming"),
  ("2,1", "2,1", None, "home"),      # no +CEREG answer: the voice and 2G/3G data sides decide, as before
])
def test_registered_dials(creg, cgreg, cereg, published):
  m = _modem(creg, cgreg, cereg, {"GsmRoaming": "1"})
  m._roaming_allowed = True
  assert m._do_searching() == State.CONNECTING
  assert m.S["registration"] == published


@pytest.mark.parametrize("creg, cgreg, cereg", [
  ("2,2", "2,2", "2,2"),
  ("2,2", "2,2", None),
  ("2,1", "2,2", "2,3"),  # LTE denied and no 2G/3G data
  ("2,3", "2,3", "2,3"),
])
def test_unregistered_keeps_searching(creg, cgreg, cereg):
  m = _modem(creg, cgreg, cereg)
  with mock.patch("os.path.exists", return_value=True):  # the AT port is still there
    assert m._do_searching() == State.SEARCHING


def test_lte_roaming_waits_while_roaming_is_off():
  m = _modem("2,2", "2,2", "2,5")
  m._roaming_allowed = False
  assert m._do_searching() == State.SEARCHING
  assert m.S["registration"] == "roaming"


def test_lte_registration_does_not_dial_with_data_off():
  m = _modem("2,2", "2,2", "2,1", {"CellularDisabled": "1"})
  assert m._do_searching() == State.SEARCHING
  assert m.S["registration"] == "home"

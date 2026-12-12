"""G-force meter: qualified observations, drive-scoped tracking, layout registry and native rendering."""

import copy
import io
import math
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from openpilot.starpilot.ui.gforce_state import (FIRM_RGB, FULL_SCALE_G, GENTLE_RGB, HARSH_RGB, MAX_STEP_NS, PREVIEW_VIEW,
                                                 STANDARD_GRAVITY, TRAIL_NS, GForceSample, GForceTracker, GForceView,
                                                 intensity_rgb, observe_gforce)
from openpilot.starpilot.ui.onroad_customization import (DEFAULT_WIDGET_ORDER, GFORCE_WIDGET, OPTIONAL_WIDGETS, PROFILES,
                                                         RUNTIME_PREVIEW_WIDGETS, customization_metadata, default_document,
                                                         validate_document)


MS = 1_000_000
DRIVE = (1, 1)


def car(**fields):
  return NS(**{'canValid': True, 'canTimeout': False, 'aEgo': 0.0, 'vEgo': 20.0, **fields})


def controls(curvature=0.0):
  return NS(curvature=curvature)


class TestObservation:
  def test_lateral_is_curvature_times_speed_squared_and_longitudinal_is_measured(self):
    sample = observe_gforce(car(aEgo=-1.5, vEgo=20.0), controls(0.005))
    assert sample == GForceSample(-1.5, 0.005 * 400, 20.0)

  @pytest.mark.parametrize('car_state, controls_state', [
    (None, controls()),
    (car(), None),
    (car(canValid=False), controls()),
    (car(canTimeout=True), controls()),
    (car(canValid=1), controls()),  # strictly Boolean, like the wheel feedback source
    (car(aEgo=math.nan), controls()),
    (car(vEgo=math.inf), controls()),
    (car(vEgo=-1.0), controls()),
    (car(), controls(math.nan)),
    (car(), NS()),
    (car(aEgo='1'), controls()),
    (car(aEgo=25.0), controls()),  # far past any tire's grip: a bad sample
    (car(vEgo=40.0), controls(0.02)),  # 32 m/s² lateral
  ])
  def test_unqualified_or_implausible_inputs_show_nothing(self, car_state, controls_state):
    assert observe_gforce(car_state, controls_state) is None


CRUISING = GForceSample(0., 0., 20.)


class TestTracker:
  def step(self, tracker, ns, sample=CRUISING, drive=DRIVE, enabled=True):
    return tracker.step(sample, now_ns=ns, drive_key=drive, enabled=enabled)

  def test_first_sample_is_immediate_then_filtered_toward_new_readings(self):
    tracker = GForceTracker()
    first = self.step(tracker, 1_000 * MS, GForceSample(STANDARD_GRAVITY * .3, 0., 20.))
    assert first is not None and first.longitudinal_g == pytest.approx(.3)
    moved = self.step(tracker, 1_050 * MS, GForceSample(0., 0., 20.))
    assert moved is not None and 0 < moved.longitudinal_g < .3
    for index in range(2, 40):
      settled = self.step(tracker, (1_000 + 50 * index) * MS, GForceSample(0., 0., 20.))
    assert settled is not None and settled.longitudinal_g == pytest.approx(0., abs=1e-3)

  def test_trail_is_bounded_by_age_and_ordered_oldest_first(self):
    tracker = GForceTracker()
    for index in range(200):
      view = self.step(tracker, index * 16 * MS, GForceSample(1., -1., 20.))
    assert view is not None
    assert len(view.trail) <= TRAIL_NS // (50 * MS) + 1
    ages = [age for _, _, age in view.trail]
    assert ages == sorted(ages, reverse=True)
    assert all(0 <= age <= 1 for age in ages)

  def test_peaks_are_drive_scoped_and_ignore_creeping(self):
    tracker = GForceTracker()
    g = STANDARD_GRAVITY
    self.step(tracker, 0, GForceSample(.5 * g, .4 * g, 0.5))  # parking lot creep never counts
    view = self.step(tracker, MAX_STEP_NS + MS, GForceSample(.2 * g, 0., 10.))
    assert view is not None and view.peak_accel_g == pytest.approx(.2) and view.peak_lateral_g == 0
    view = self.step(tracker, 2 * MAX_STEP_NS + 2 * MS, GForceSample(-.35 * g, -.25 * g, 10.))
    assert view is not None
    assert (view.peak_accel_g, view.peak_brake_g, view.peak_lateral_g) == pytest.approx((.2, .35, .25))
    fresh = self.step(tracker, 2 * MAX_STEP_NS + 50 * MS, GForceSample(0., 0., 10.), drive=(2, 2))
    assert fresh is not None and (fresh.peak_accel_g, fresh.peak_brake_g, fresh.peak_lateral_g) == (0, 0, 0)

  def test_stale_source_hides_the_point_but_keeps_peaks(self):
    tracker = GForceTracker()
    self.step(tracker, 0, GForceSample(.3 * STANDARD_GRAVITY, 0., 10.))
    assert self.step(tracker, 50 * MS, None) is None
    view = self.step(tracker, 100 * MS, GForceSample(0., 0., 10.))
    assert view is not None and view.longitudinal_g == 0 and view.trail == ((0., 0., 0.),)
    assert view.peak_accel_g == pytest.approx(.3)

  def test_disabled_offroad_and_backwards_time_reset_everything(self):
    for reset in ({'enabled': False}, {'drive': None}):
      tracker = GForceTracker()
      self.step(tracker, 0, GForceSample(.3 * STANDARD_GRAVITY, 0., 10.))
      assert self.step(tracker, 50 * MS, **reset) is None
      view = self.step(tracker, 100 * MS)
      assert view is not None and view.peak_accel_g == 0
    tracker = GForceTracker()
    self.step(tracker, 1_000 * MS, GForceSample(.3 * STANDARD_GRAVITY, 0., 10.))
    assert self.step(tracker, 500 * MS) is None  # replay jumped backwards
    view = self.step(tracker, 550 * MS)
    assert view is not None and view.peak_accel_g == 0

  def test_long_gap_restarts_the_filter_instead_of_smearing(self):
    tracker = GForceTracker()
    self.step(tracker, 0, GForceSample(0., 0., 20.))
    view = self.step(tracker, MAX_STEP_NS + MS, GForceSample(.25 * STANDARD_GRAVITY, 0., 20.))
    assert view is not None and view.longitudinal_g == pytest.approx(.25)


class TestPresentation:
  def test_intensity_runs_green_amber_red(self):
    assert intensity_rgb(0.) == intensity_rgb(.15) == GENTLE_RGB
    assert intensity_rgb(.30) == FIRM_RGB
    assert intensity_rgb(.45) == intensity_rgb(2.) == HARSH_RGB
    reds = [intensity_rgb(g / 100)[0] for g in range(15, 31)]
    assert reds == sorted(reds)

  def test_meter_point_directions_and_rim_clamp(self):
    from openpilot.starpilot.ui.onroad_gforce import meter_point
    assert meter_point(FULL_SCALE_G / 2, 0., 0., 0., 100.) == pytest.approx((0., -50.))  # speeding up is up
    assert meter_point(-FULL_SCALE_G / 2, 0., 0., 0., 100.) == pytest.approx((0., 50.))  # braking is down
    assert meter_point(0., FULL_SCALE_G / 2, 0., 0., 100.) == pytest.approx((-50., 0.))  # a left turn is left
    x, y = meter_point(3., 3., 10., 20., 100.)
    assert math.hypot(x - 10., y - 20.) == pytest.approx(100.)

  @pytest.mark.parametrize('fields', [
    {'longitudinal_g': math.nan}, {'peak_brake_g': -.1}, {'trail': ((0., 0., 1.5),)}, {'trail': ((0., math.inf, .5),)},
  ])
  def test_view_rejects_invalid_readings(self, fields):
    with pytest.raises(ValueError):
      replace(PREVIEW_VIEW, **fields)

  def test_onroad_state_accepts_only_a_view(self):
    from openpilot.starpilot.ui.onroad_state import OnroadState, SpeedLimitObservation
    state = OnroadState(engaged=True, camera_available=False, speed_mps=10., cruise_kph=None,
                        speed_limit=SpeedLimitObservation(), gforce=PREVIEW_VIEW)
    assert state.gforce is PREVIEW_VIEW
    with pytest.raises(ValueError):
      replace(state, gforce=(0.1, 0.2))


class TestRegistry:
  def test_large_only_optional_and_off_by_default(self):
    widget = PROFILES['large']['widgets'][GFORCE_WIDGET]
    assert widget['default']['enabled'] is False and GFORCE_WIDGET in OPTIONAL_WIDGETS
    assert GFORCE_WIDGET not in PROFILES['compact']['widgets']
    assert GFORCE_WIDGET in DEFAULT_WIDGET_ORDER['large'] and GFORCE_WIDGET in RUNTIME_PREVIEW_WIDGETS['large']
    assert validate_document(default_document())['layouts']['large'][GFORCE_WIDGET]['enabled'] is False
    assert GFORCE_WIDGET in customization_metadata()['profiles']['large']['widgets']

  def test_documents_saved_before_the_meter_gain_it_turned_off(self):
    older = default_document()
    older['layouts']['large'].pop(GFORCE_WIDGET)
    older['widgetOrder'] = {'large': [key for key in DEFAULT_WIDGET_ORDER['large'] if key != GFORCE_WIDGET]}
    upgraded = validate_document(copy.deepcopy(older))
    assert upgraded['layouts']['large'][GFORCE_WIDGET] == PROFILES['large']['widgets'][GFORCE_WIDGET]['default']
    assert upgraded['widgetOrder']['large'][-1] == GFORCE_WIDGET

  def test_placement_is_validated_like_other_widgets(self):
    document = default_document()
    document['layouts']['large'][GFORCE_WIDGET].update(enabled=True, x=600, y=300)
    assert validate_document(copy.deepcopy(document))['layouts']['large'][GFORCE_WIDGET]['x'] == 600
    for bad in ({'x': 5000}, {'enabled': 1}, {'size': 3}):
      broken = copy.deepcopy(document)
      broken['layouts']['large'][GFORCE_WIDGET].update(bad)
      with pytest.raises(ValueError):
        validate_document(broken)

  def test_starport_projection_leaves_the_meter_on_the_comma_screen(self):
    from openpilot.starpilot.system.starport.projection_layout import layout_metadata_for_viewport
    metadata = layout_metadata_for_viewport((2880, 1080))
    assert GFORCE_WIDGET not in metadata['widgets']
    assert GFORCE_WIDGET not in metadata['widgetOrder'] and GFORCE_WIDGET not in metadata['runtimePreviewWidgets']


class TestSnapshot:
  def build(self, enabled, profile='large', **car_fields):
    from openpilot.starpilot.ui.runtime_snapshot import RuntimeSnapshotAdapter
    from openpilot.starpilot.ui.shell import ShellMode
    from openpilot.starpilot.ui.tests.test_runtime_snapshot import NOW, ui_fake
    ui = ui_fake()
    state = ui.sm.messages['carState']
    for name, value in {'canValid': True, 'canTimeout': False, 'aEgo': -2.0, 'vEgo': 20.0, **car_fields}.items():
      setattr(state, name, value)
    ui.sm.put('controlsState', NS(curvature=0.004))
    document = default_document()
    document['layouts']['large'][GFORCE_WIDGET]['enabled'] = enabled
    with patch('openpilot.starpilot.ui.runtime_snapshot.read_customization', return_value=document):
      return RuntimeSnapshotAdapter(ui).build(ShellMode.ONROAD, now_ns=NOW, stopped_timer_profile=profile).onroad

  def test_enabled_large_meter_reads_the_current_drive(self):
    view = self.build(True).gforce
    assert view is not None
    assert view.longitudinal_g == pytest.approx(-2.0 / STANDARD_GRAVITY)
    assert view.lateral_g == pytest.approx(0.004 * 400 / STANDARD_GRAVITY)

  def test_disabled_compact_or_invalid_sources_carry_nothing(self):
    assert self.build(False).gforce is None
    assert self.build(True, profile='compact').gforce is None
    assert self.build(True, canValid=False).gforce is None


def test_native_meter_draws_inside_its_box():
  from PIL import Image
  from openpilot.starpilot.ui.layout_preview_renderer import _Canvas, sample_state
  from openpilot.starpilot.ui.presentation import Profile
  from openpilot.starpilot.ui.raylib import rl

  document = default_document()
  document['layouts']['large'][GFORCE_WIDGET].update(enabled=True, x=600, y=300)
  document = validate_document(document)
  own_window = not rl.is_window_ready()
  if own_window:
    rl.init_window(128, 128, 'G-force meter')
  canvas = _Canvas(Profile.LARGE)
  try:
    sprites = {}
    for name, view in (('reading', PREVIEW_VIEW), ('empty', None)):
      state = replace(sample_state('engaged', document), gforce=view)
      png = canvas.render_widget_art(state, document['layouts']['large'])
      import json
      with Image.open(io.BytesIO(png)) as image:
        tile = json.loads(image.info['starpilot-widget-art'])['sprites'][GFORCE_WIDGET]
        assert tile['visible'] and (tile['width'], tile['height']) == (280, 380)
        crop = image.crop((tile['x'], tile['y'], tile['x'] + tile['width'], tile['y'] + tile['height'])).convert('RGBA')
        sprites[name] = crop.tobytes()
    assert sprites['reading'] != sprites['empty']
    hidden = replace(sample_state('engaged', document), gforce=PREVIEW_VIEW)
    hidden = replace(hidden, customization=default_document())
    png = canvas.render_widget_art(hidden, hidden.customization['layouts']['large'])
    with Image.open(io.BytesIO(png)) as image:
      import json
      assert json.loads(image.info['starpilot-widget-art'])['sprites'][GFORCE_WIDGET]['visible'] is False
  finally:
    canvas.close()
    if own_window:
      rl.close_window()


def test_preview_sample_is_a_valid_mid_corner_reading():
  assert isinstance(PREVIEW_VIEW, GForceView) and 0 < PREVIEW_VIEW.total_g < FULL_SCALE_G
  assert PREVIEW_VIEW.trail[0][2] == 1 and PREVIEW_VIEW.trail[-1][2] < 1

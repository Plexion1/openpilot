"""Friction-circle rendering for the G-force meter widget."""

import math
from typing import Any

from openpilot.starpilot.ui.raylib import rl

from openpilot.starpilot.ui.gforce_state import FULL_SCALE_G, RINGS_G, intensity_rgb
from openpilot.starpilot.ui.onroad_customization import GFORCE_WIDGET, placement, rgba, widget_size
from openpilot.starpilot.ui.onroad_widget_style import draw_widget_frame
from openpilot.starpilot.ui.presentation import FontRole


def meter_point(longitudinal_g: float, lateral_g: float, center_x: float, center_y: float, radius: float) -> tuple[float, float]:
  """Screen point for a reading: speeding up is up, braking is down, a left turn is left; clamped to the rim."""
  dx, dy = -lateral_g / FULL_SCALE_G, -longitudinal_g / FULL_SCALE_G
  distance = math.hypot(dx, dy)
  if distance > 1:
    dx, dy = dx / distance, dy / distance
  return center_x + dx * radius, center_y + dy * radius


def gforce_text(value: float) -> str:
  return f"{abs(value):.2f}"


def render_gforce(fonts: Any, state: Any, x_shift: float = 0) -> None:
  profile = fonts.profile
  position = placement(state.customization, profile, GFORCE_WIDGET)
  width, height = widget_size(state.customization, profile, GFORCE_WIDGET)
  x, y = position["x"] + x_shift, position["y"]
  view = state.gforce
  draw_widget_frame(rl.Rectangle(x, y, width, height), state.customization, profile, GFORCE_WIDGET)
  text = rl.Color(*rgba(state.customization, "text", profile, GFORCE_WIDGET))
  muted = rl.Color(text.r, text.g, text.b, min(text.a, 150))

  radius = (width - 48) / 2
  cx, cy = x + width / 2, y + 18 + radius
  for ring in RINGS_G:
    alpha = 110 if ring == RINGS_G[-1] else 55
    rl.draw_ring(rl.Vector2(cx, cy), radius * ring / FULL_SCALE_G - 1.5, radius * ring / FULL_SCALE_G + 1.5,
                 0, 360, 72, rl.Color(255, 255, 255, alpha))
  cross = rl.Color(255, 255, 255, 45)
  rl.draw_line_ex(rl.Vector2(cx - radius, cy), rl.Vector2(cx + radius, cy), 2, cross)
  rl.draw_line_ex(rl.Vector2(cx, cy - radius), rl.Vector2(cx, cy + radius), 2, cross)
  label_size = 16
  for ring in RINGS_G[:-1]:
    label = f"{ring:.1f}"
    offset = radius * ring / FULL_SCALE_G * math.sqrt(.5)
    fonts.draw(label, FontRole.NORMAL, label_size, cx + offset + 4, cy - offset - label_size - 2, muted)

  value_y = cy + radius + 12
  if view is None:
    rl.draw_circle_v(rl.Vector2(cx, cy), 9, rl.Color(160, 166, 176, 160))
    message = "No data"
    measured = fonts.measure(message, FontRole.SEMI_BOLD, 30)
    fonts.draw(message, FontRole.SEMI_BOLD, 30, cx - measured.width / 2, value_y + 6, muted)
    return

  rgb = intensity_rgb(view.total_g)
  for lon, lat, age in view.trail:
    tx, ty = meter_point(lon, lat, cx, cy, radius)
    rl.draw_circle_v(rl.Vector2(tx, ty), 6, rl.Color(*rgb, round(140 * max(0., 1. - age))))
  px, py = meter_point(view.longitudinal_g, view.lateral_g, cx, cy, radius)
  rl.draw_circle_v(rl.Vector2(px, py), 17, rl.Color(0, 0, 0, 120))
  rl.draw_circle_v(rl.Vector2(px, py), 14, rl.Color(*rgb, 255))
  rl.draw_ring(rl.Vector2(px, py), 14, 17, 0, 360, 36, rl.Color(255, 255, 255, 230))

  value = gforce_text(view.total_g)
  value_size, unit_size = 46, 26
  measured = fonts.measure(value, FontRole.SEMI_BOLD, value_size)
  unit = fonts.measure(" g", FontRole.SEMI_BOLD, unit_size)
  left = cx - (measured.width + unit.width) / 2
  fonts.draw(value, FontRole.SEMI_BOLD, value_size, left, value_y, text)
  fonts.draw(" g", FontRole.SEMI_BOLD, unit_size, left + measured.width, value_y + value_size * .42, muted)

  peaks_y = value_y + 56
  column = (width - 24) / 3
  for index, (label, peak) in enumerate((("ACCEL", view.peak_accel_g), ("BRAKE", view.peak_brake_g),
                                         ("TURN", view.peak_lateral_g))):
    middle = x + 12 + column * (index + .5)
    shown = gforce_text(peak)
    label_width = fonts.measure(label, FontRole.SEMI_BOLD, 15).width
    shown_width = fonts.measure(shown, FontRole.SEMI_BOLD, 24).width
    fonts.draw(label, FontRole.SEMI_BOLD, 15, middle - label_width / 2, peaks_y, muted)
    fonts.draw(shown, FontRole.SEMI_BOLD, 24, middle - shown_width / 2, peaks_y + 20, rl.Color(*intensity_rgb(peak), text.a))

"""Tests for frontend.theme color helpers."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from frontend.theme import (
    _color_to_rgb,
    _darken_color,
    _lighten_color,
    configure_ttk_styles,
    get_contrast_foreground,
    get_select_colors,
)


class TestColorToRgb:
    def test_empty_returns_none(self) -> None:
        assert _color_to_rgb("") is None
        assert _color_to_rgb("   ") is None

    def test_hex_6_digits(self) -> None:
        assert _color_to_rgb("#ffffff") == (255, 255, 255)
        assert _color_to_rgb("#000000") == (0, 0, 0)
        assert _color_to_rgb("#ff0000") == (255, 0, 0)

    def test_hex_3_digits(self) -> None:
        assert _color_to_rgb("#fff") == (255, 255, 255)
        assert _color_to_rgb("#f00") == (255, 0, 0)

    def test_invalid_hex_returns_none(self) -> None:
        assert _color_to_rgb("#gggggg") is None
        assert _color_to_rgb("#12") is None


class TestLightenColor:
    def test_white_unchanged(self) -> None:
        result = _lighten_color("#ffffff", factor=0.2)
        assert result == "#ffffff"

    def test_black_lightened(self) -> None:
        result = _lighten_color("#000000", factor=0.2)
        r, g, b = int(result[1:3], 16), int(result[3:5], 16), int(result[5:7], 16)
        assert r == g == b
        assert r > 0

    def test_invalid_returns_derived_from_theme(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # When theme fallback also fails to parse, use final fallback
        def mock_get_env(key: str) -> str:
            return "notacolor"  # Invalid, so _color_to_rgb returns None

        monkeypatch.setattr("frontend.theme.get_env_from_schema", mock_get_env)
        assert _lighten_color("notacolor", factor=0.2) == "#ffffff"

    def test_invalid_uses_theme_foreground_when_available(self) -> None:
        # With default theme, invalid color falls back to UI_FOREGROUND
        result = _lighten_color("notacolor", factor=0.2)
        assert result.startswith("#") and len(result) == 7
        r = int(result[1:3], 16)
        assert r >= 200  # Lightened color should be bright


class TestDarkenColor:
    def test_black_unchanged(self) -> None:
        result = _darken_color("#000000", factor=0.25)
        assert result == "#000000"

    def test_white_darkened(self) -> None:
        result = _darken_color("#ffffff", factor=0.25)
        r, g, b = int(result[1:3], 16), int(result[3:5], 16), int(result[5:7], 16)
        assert r == g == b
        assert r < 255

    def test_invalid_returns_derived_from_theme(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # When theme fallback also fails to parse, use final fallback
        def mock_get_env(key: str) -> str:
            return "notacolor"  # Invalid, so _color_to_rgb returns None

        monkeypatch.setattr("frontend.theme.get_env_from_schema", mock_get_env)
        result = _darken_color("notacolor", factor=0.25)
        assert result == "#1e1e1e"

    def test_invalid_uses_theme_background_when_available(self) -> None:
        # With default theme, invalid color falls back to UI_BACKGROUND
        result = _darken_color("notacolor", factor=0.25)
        assert result.startswith("#") and len(result) == 7
        r = int(result[1:3], 16)
        assert r <= 32  # Darkened color should be dark


class TestGetContrastForeground:
    def test_light_bg_returns_black(self) -> None:
        assert get_contrast_foreground("#ffffff") == "#000000"
        assert get_contrast_foreground("#cccccc") == "#000000"
        # Hex avoids platform differences (named colors parse differently on Linux CI)
        assert get_contrast_foreground("#32cd32") == "#000000"  # lime green

    def test_dark_bg_returns_white(self) -> None:
        assert get_contrast_foreground("#000000") == "#ffffff"
        assert get_contrast_foreground("#181818") == "#ffffff"
        assert get_contrast_foreground("#1e1e1e") == "#ffffff"


class TestGetSelectColors:
    def test_returns_tuple_of_two_hex(self) -> None:
        bg, fg = get_select_colors("#1F1F1F", "#CCCCCC")
        assert bg.startswith("#") and len(bg) == 7
        assert fg.startswith("#") and len(fg) == 7

    def test_select_bg_darker_than_element(self) -> None:
        element_bg = "#808080"
        select_bg, _ = get_select_colors(element_bg, "#ffffff")
        r = int(select_bg[1:3], 16)
        assert r < 0x80


def test_regular_primary_and_secondary_buttons_share_geometry() -> None:
    with patch("frontend.theme.ttk.Style") as style_factory:
        configure_ttk_styles(MagicMock())
    style = style_factory.return_value
    settings = {call.args[0]: call.kwargs for call in style.configure.call_args_list}
    for key in ("font", "padding", "width", "borderwidth"):
        assert settings["Primary.TButton"][key] == settings["Secondary.TButton"][key]
        assert settings["Primary.TButton"][key] == settings["TButton"][key]
    assert settings["Small.TButton"]["width"] == 0

"""Modifier + key chords must reach the host with the key, not just the modifier."""
import glfw
import pytest

from isharescreen.frontend.desktop.keymap import modifier_chord_keysym


def _no_name(_key, _scancode):
    return None


@pytest.mark.parametrize("key,expected", [
    (glfw.KEY_COMMA, ord(",")), (glfw.KEY_EQUAL, ord("=")), (glfw.KEY_MINUS, ord("-")),
    (glfw.KEY_LEFT_BRACKET, ord("[")), (glfw.KEY_SLASH, ord("/")),
    (glfw.KEY_GRAVE_ACCENT, ord("`")), (glfw.KEY_C, ord("c")), (glfw.KEY_5, ord("5")),
])
def test_ctrl_chords_resolve_a_keysym(key, expected):
    assert modifier_chord_keysym(key, 0, glfw.MOD_CONTROL, key_name=_no_name) == expected


def test_punctuation_uses_the_layout_character():
    assert modifier_chord_keysym(glfw.KEY_SEMICOLON, 0, glfw.MOD_SUPER,
                                 key_name=lambda k, s: "ö") == 0xF6
    assert modifier_chord_keysym(glfw.KEY_SEMICOLON, 0, glfw.MOD_SUPER,
                                 key_name=lambda k, s: "ś") == 0x0100015B


def test_unmodified_and_non_printable_keys_are_left_alone():
    assert modifier_chord_keysym(glfw.KEY_COMMA, 0, 0, key_name=_no_name) == 0
    assert modifier_chord_keysym(glfw.KEY_F1, 0, glfw.MOD_CONTROL, key_name=_no_name) == 0


def test_windows_altgr_punctuation_is_left_to_the_char_callback(monkeypatch):
    from isharescreen.frontend.desktop import keymap
    monkeypatch.setattr(keymap.sys, "platform", "win32")
    altgr = glfw.MOD_CONTROL | glfw.MOD_ALT
    assert modifier_chord_keysym(glfw.KEY_MINUS, 0, altgr, key_name=_no_name) == 0
    assert modifier_chord_keysym(glfw.KEY_MINUS, 0, glfw.MOD_CONTROL, key_name=_no_name) == ord("-")

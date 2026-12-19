"""Translation tables: glfw input codes → wire-format codes.

GLFW reports physical keys (`GLFW_KEY_*`) and platform mouse buttons.
The host's RFB handler expects X11 keysyms for keys (`0xff08` =
Backspace, etc.) and Apple's non-standard pointer-button bitmask for
mouse (bit 1 = right, bit 2 = middle — see `protocol.rfb.BTN_*`).

Key events are split between two callbacks:
  * `set_key_callback`  — reports physical key + modifiers; we use it
                          for special keys (arrows, function, modifiers)
  * `set_char_callback` — reports the typed Unicode codepoint with the
                          user's current keyboard layout already
                          applied; we use it for printable characters
                          so AZERTY / Dvorak / Shift behave correctly.
"""
from __future__ import annotations

import sys

import glfw

from ...proxy.protocol.rfb import BTN_LEFT, BTN_MIDDLE, BTN_RIGHT


def option_keysyms(platform: str) -> tuple[int, int]:
    """Keysyms for the left/right Alt (Option) keys.

    screensharingd maps Meta_L/R to Option and Alt_L/R to Command. A Mac's
    Option key must therefore be sent as Meta; a PC's Alt key sits where
    Command does (beside the space bar), so it stays Alt.
    """
    return (0xffe7, 0xffe8) if platform == "darwin" else (0xffe9, 0xffea)


_ALT_L, _ALT_R = option_keysyms(sys.platform)


# Physical glfw key code → X11 keysym. Only special / non-printable
# keys belong here; printable ASCII is routed through char_callback so
# the user's keyboard layout is honoured.
GLFW_KEY_TO_X11: dict[int, int] = {
    glfw.KEY_ESCAPE:        0xff1b,
    glfw.KEY_TAB:           0xff09,
    glfw.KEY_BACKSPACE:     0xff08,
    glfw.KEY_ENTER:         0xff0d,
    glfw.KEY_DELETE:        0xffff,
    glfw.KEY_INSERT:        0xff63,
    glfw.KEY_HOME:          0xff50,
    glfw.KEY_END:           0xff57,
    glfw.KEY_PAGE_UP:       0xff55,
    glfw.KEY_PAGE_DOWN:     0xff56,
    glfw.KEY_LEFT:          0xff51,
    glfw.KEY_UP:            0xff52,
    glfw.KEY_RIGHT:         0xff53,
    glfw.KEY_DOWN:          0xff54,
    glfw.KEY_LEFT_SHIFT:    0xffe1,
    glfw.KEY_RIGHT_SHIFT:   0xffe2,
    glfw.KEY_LEFT_CONTROL:  0xffe3,
    glfw.KEY_RIGHT_CONTROL: 0xffe4,
    glfw.KEY_LEFT_ALT:      _ALT_L,
    glfw.KEY_RIGHT_ALT:     _ALT_R,
    glfw.KEY_LEFT_SUPER:    0xffeb,
    glfw.KEY_RIGHT_SUPER:   0xffec,
    glfw.KEY_CAPS_LOCK:     0xffe5,
    glfw.KEY_F1: 0xffbe, glfw.KEY_F2: 0xffbf, glfw.KEY_F3: 0xffc0,
    glfw.KEY_F4: 0xffc1, glfw.KEY_F5: 0xffc2, glfw.KEY_F6: 0xffc3,
    glfw.KEY_F7: 0xffc4, glfw.KEY_F8: 0xffc5, glfw.KEY_F9: 0xffc6,
    glfw.KEY_F10: 0xffc7, glfw.KEY_F11: 0xffc8, glfw.KEY_F12: 0xffc9,
    # Space is intentionally NOT here — letting `on_key` send it would
    # duplicate every spacebar press because `on_char` also fires for
    # the space character. The modifier-held branch in `on_key`
    # synthesises space when a modifier is down (Ctrl+Space, etc),
    # since `on_char` doesn't fire under a modifier.
}


# On macOS, Option + key types a character that on_char sends, so on_key
# must not also send the base key (the host would type both).
OPTION_TYPES_TEXT = sys.platform == "darwin"


# Punctuation keys. GLFW key codes name US-layout positions, and for these
# keys the code equals the key's unshifted US ASCII character.
_GLFW_PUNCTUATION_KEYS = frozenset((
    glfw.KEY_APOSTROPHE, glfw.KEY_COMMA, glfw.KEY_MINUS, glfw.KEY_PERIOD,
    glfw.KEY_SLASH, glfw.KEY_SEMICOLON, glfw.KEY_EQUAL, glfw.KEY_LEFT_BRACKET,
    glfw.KEY_BACKSLASH, glfw.KEY_RIGHT_BRACKET, glfw.KEY_GRAVE_ACCENT,
))


def _char_keysym(ch: str) -> int:
    cp = ord(ch)
    return cp if cp <= 0xFF else 0x01000000 | cp


def modifier_chord_keysym(key: int, scancode: int, mods: int, key_name=None) -> int:
    """Keysym for a printable key pressed with Ctrl, Cmd or Alt held, else 0.

    GLFW sends no char event for these chords (Cmd on macOS, Ctrl/Alt on
    X11), so the key callback must supply the character itself; without it
    the host sees only the modifier. Letters and digits use their key
    position. Punctuation uses the layout's character from
    `glfw.get_key_name` when available (Cmd+, on any layout), falling back
    to the US character. Returns 0 when Option alone is held on macOS,
    where Option types text and the char callback sends it.
    """
    held = mods & (glfw.MOD_CONTROL | glfw.MOD_SUPER | glfw.MOD_ALT)
    if not held or (held == glfw.MOD_ALT and OPTION_TYPES_TEXT):
        return 0
    if glfw.KEY_A <= key <= glfw.KEY_Z:
        return ord("a") + (key - glfw.KEY_A)
    if glfw.KEY_0 <= key <= glfw.KEY_9:
        return ord("0") + (key - glfw.KEY_0)
    if key == glfw.KEY_SPACE:
        return ord(" ")
    if key in _GLFW_PUNCTUATION_KEYS:
        if sys.platform == "win32" and held == glfw.MOD_CONTROL | glfw.MOD_ALT:
            # Windows reports AltGr as Ctrl+Alt and still delivers the AltGr
            # character through the char callback; sending the key too
            # would type two characters.
            return 0
        lookup = glfw.get_key_name if key_name is None else key_name
        try:
            name = lookup(key, scancode)
        except Exception:
            name = None
        if name and len(name) == 1:
            return _char_keysym(name)
        return key
    return 0


def glfw_button_to_rfb_bit(glfw_button: int) -> int:
    """Translate a glfw mouse-button code to Apple's RFB pointer-mask
    bit. Returns 0 for unsupported buttons (extras 4 + 5)."""
    if glfw_button == glfw.MOUSE_BUTTON_LEFT:
        return BTN_LEFT
    if glfw_button == glfw.MOUSE_BUTTON_RIGHT:
        return BTN_RIGHT
    if glfw_button == glfw.MOUSE_BUTTON_MIDDLE:
        return BTN_MIDDLE
    return 0


__all__ = ["GLFW_KEY_TO_X11", "OPTION_TYPES_TEXT", "glfw_button_to_rfb_bit", "modifier_chord_keysym",
           "option_keysyms"]

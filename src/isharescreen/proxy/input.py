"""InputController — sends user input back to the host over the RFB control sock.

Frontends instantiate one and route their UI events through it. The
controller serialises wire events with the active stream cipher and
ships them over the shared TCP socket.

Coordinates arrive in the source-stream pixel space
(0..server_w, 0..server_h); no scaling is performed here.

All mouse events are wrapped in msg 0x10
HandleEncryptedEventMessage — Apple's stock client sends zero
msg 0x05 PointerEvents in either cmd=1 (share-console) or cmd=2
(alt-user) HP modes; every pointer event is msg 0x10. The msg 0x05
path still works for our uid on cmd=1 but bypasses cursor-tracker
side-effects that the msg 0x10 path triggers, hurting cursor-shape
responsiveness. Keyboard input still uses msg 0x04 KeyEvent.
"""
from __future__ import annotations

import logging
import socket
import struct
import threading
from typing import Optional

from Crypto.Cipher import AES

from .protocol.clipboard import (
    build_auto_pasteboard_msg,
    build_clipboard_request,
    build_clipboard_send,
)
from .protocol.enc1103 import MAX_RECORD_PLAINTEXT, RecordTooLarge, StreamCipher
from .protocol.rfb import (
    BTN_SCROLL_DOWN,
    BTN_SCROLL_LEFT,
    BTN_SCROLL_RIGHT,
    BTN_SCROLL_UP,
    build_key_event,
    build_pointer_event,
)


log = logging.getLogger(__name__)

_SCROLL_BITS = BTN_SCROLL_UP | BTN_SCROLL_DOWN | BTN_SCROLL_LEFT | BTN_SCROLL_RIGHT
# Wheel ticks accepted per axis per scroll_event call. The frontends already
# send at most 50; this bounds untrusted callers (the browser bridge).
MAX_SCROLL_TICKS = 64
# Ticks one queued scroll command may accumulate while the writer is behind.
_MAX_PENDING_SCROLL_TICKS = 256


def _scroll_steps(dx, dy) -> list[tuple[int, int]]:
    """(scroll bit, tick count) per axis, vertical first, clamped."""
    steps = []
    for delta, negative, positive in (
        (dy, BTN_SCROLL_UP, BTN_SCROLL_DOWN),
        (dx, BTN_SCROLL_LEFT, BTN_SCROLL_RIGHT),
    ):
        ticks = min(abs(int(delta)), MAX_SCROLL_TICKS)
        if ticks:
            steps.append((negative if delta < 0 else positive, ticks))
    return steps


def _build_msg10_pointer(
    cbc_key: bytes, buttons: int, x: int, y: int,
) -> bytes:
    """Build an 18-byte msg 0x10 HandleEncryptedEventMessage wrapping
    one pointer event. Reverse-engineered from screensharingd
    HandleEncryptedEventMessage.

    Wire format (18 bytes):
        [0]        0x10                msg type
        [1]        pad
        [2..17]    16B AES-128-ECB ciphertext

    Plaintext (16 bytes), encrypted with cbc_key (the post-toggle
    cryptor that replaced the SRP-K-derived ecb_key inside
    HandleSetEncryptionMessage when iss sent msg 0x12):
        [0..9]     pad/timing — 10 bytes (daemon byte-swaps as 2×u32
                                but doesn't enforce values)
        [10]       0xff sentinel  (REQUIRED — the daemon checks this
                                byte and drops the event if not 0xff)
        [11]       button mask    (Apple-style: bit0=L, bit1=R, bit2=M)
        [12..13]   u16 BE x       (in server-screen pixels)
        [14..15]   u16 BE y
    """
    plaintext = (
        b"\x00" * 10
        + b"\xff"
        + bytes([buttons & 0xff])
        + struct.pack(">HH", x & 0xffff, y & 0xffff)
    )
    assert len(plaintext) == 16, len(plaintext)
    aes = AES.new(cbc_key[:16], AES.MODE_ECB)
    ct = aes.encrypt(plaintext)
    return bytes([0x10, 0x00]) + ct


class InputController:
    """Thread-safe wrapper around the RFB control socket.

    Socket errors during reconnect are contained here. Live sessions use the
    AsyncInputController subclass so UI callbacks never execute socket writes. Resolution is only used to clamp
    out-of-range pointer coordinates; accurate clamping prevents wrap-around
    bugs in the macOS pointer handler.
    """

    def __init__(
        self,
        sock: socket.socket,
        cipher: Optional[StreamCipher],
        *,
        server_width: int,
        server_height: int,
        alt_session: bool = False,
    ) -> None:
        self._sock = sock
        self._cipher = cipher
        self._w = server_width
        self._h = server_height
        self._alt_session = alt_session
        self._lock = threading.Lock()
        self._closed = False
        # Mouse buttons currently held on the host, so a scroll tick keeps
        # them pressed instead of releasing a drag.
        self._held_buttons = 0
        # Cumulative TX packet counter; Session reads it for the
        # periodic profile log so the operator can confirm iss is
        # actually sending input (mouse/key/clipboard) to the host.
        self.tx_pkts = 0

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def set_server_dims(self, w: int, h: int) -> None:
        """Update the pointer clamp bounds after a mid-session resolution
        change (dynamic resolution). These must track the canvas the
        frontend maps clicks into (`Session.canvas_dims`); if they go stale
        the host places the cursor in the wrong place after a resize."""
        if w > 0 and h > 0:
            self._w = w
            self._h = h

    # ── public event API ──────────────────────────────────────────────

    def pointer_event(self, buttons: int, x: int, y: int) -> None:
        self._held_buttons = int(buttons) & ~_SCROLL_BITS
        cx = max(0, min(self._w - 1, int(x)))
        cy = max(0, min(self._h - 1, int(y)))
        if self._cipher is not None:
            # Apple's stock HP client (both cmd=1 console-share and
            # cmd=2 alt-user) wraps every pointer event in msg 0x10
            # HandleEncryptedEventMessage rather than the standard
            # msg 0x05 PointerEvent. The msg 0x05 path may still work
            # for our uid (it drives the host fine) but bypasses
            # cursor-tracker side-effects that fire on the msg 0x10
            # path; matching the wrapper gets us cursor-shape
            # responsiveness parity.
            msg = _build_msg10_pointer(
                self._cipher.cbc_key, buttons, cx, cy,
            )
        else:
            msg = build_pointer_event(buttons=buttons, x=cx, y=cy)
        self._send(msg)

    def scroll_event(self, x: int, y: int, dx: int, dy: int) -> None:
        """Send wheel ticks: negative dx/dy scroll left/up, positive right/down.

        Apple handles vertical scroll with button bits 3/4 and horizontal
        scroll with bits 5/6 (see docs/apple_vnc_rfc.md, section 8.1.1).
        Each tick uses a press/release pair. Emit the axes separately: the
        host checks scroll bits in order and handles only one per event.
        Buttons held for a drag stay set in every event, so scrolling does
        not release them. At most `MAX_SCROLL_TICKS` ticks per axis are sent.
        """
        held = self._held_buttons
        for bit, ticks in _scroll_steps(dx, dy):
            for _ in range(ticks):
                self.pointer_event(held | bit, x, y)
                self.pointer_event(held, x, y)

    def key_event(self, down: bool, keysym: int) -> None:
        if not keysym:
            return
        self._send(build_key_event(down=bool(down), keysym=int(keysym)))

    def request_framebuffer_update(
        self, *, incremental: bool = True,
        x: int = 0, y: int = 0, w: int = 1, h: int = 1,
    ) -> None:
        """msg 0x03 FramebufferUpdateRequest — used as the cursor-pipeline
        keepalive. The daemon re-arms its cursor (enc 1104) sender after each
        rect it sends and needs a fresh request to keep going; SS.app polls
        continuously so its cursor never freezes, iss historically requested
        once at startup and stopped. We poll a MINIMAL 1x1 region: the cursor
        pseudo-encoding is region-independent (sent whenever the cursor
        changes against any outstanding request), so a 1x1 request re-arms it
        WITHOUT making the daemon answer with full-screen video rects — a
        full-screen request does pull video over the RFB channel and
        destabilises the HP RTP stream (why the earlier full-screen attempt
        was reverted)."""
        self._send(struct.pack(
            ">BBHHHH", 0x03, 1 if incremental else 0, x, y, w, h,
        ))

    def send_clipboard_enable(self) -> None:
        """msg 0x15 — ask screensharingd to enable autopasteboard. Mode 1 =
        "start monitoring local pasteboard" per ScreensharingAgent's
        agent_SSAgent_AutoPasteboardCommand_rpc handler. Mode 2 gets
        rejected by the agent ("unknown command") so monitoring never
        starts and proactive change notifications never fire."""
        self._send(build_auto_pasteboard_msg(mode=1))

    def send_clipboard_fetch(self) -> None:
        """msg 0x0b — request the remote clipboard contents in full."""
        self._send(build_clipboard_request(promise_only=False))

    def cut_text(self, text: str) -> None:
        """Send local clipboard text to the host so it lands on the Mac's
        NSPasteboard with a `public.utf8-plain-text` flavor.

        Uses Apple's rich-format msg 0x1f path (HandleViewerClipboardSend)
        rather than RFB's standard msg 0x06 ClientCutText. Apple's daemon
        routes msg 0x06 to the legacy Pasteboard Manager scrap only —
        modern Mac apps reading NSPasteboard for `public.utf8-plain-text`
        find nothing and silently fail to paste. msg 0x1f writes the
        proper utf-8 flavor so paste actually works."""
        if not text:
            return
        msg = build_clipboard_send(text)
        if self._cipher is not None and len(msg) > MAX_RECORD_PLAINTEXT:
            # One enc1103 frame carries at most ~64 KB. Sending a larger
            # record would fail inside the writer; skip it instead.
            log.warning("clipboard not sent to host: %d-byte compressed record "
                        "exceeds the %d-byte control frame limit",
                        len(msg), MAX_RECORD_PLAINTEXT)
            return
        self._send(msg)

    def send_record(self, payload: bytes) -> None:
        """Send an already-built control message in input/control order."""
        self._send(payload)

    # ── internals ─────────────────────────────────────────────────────

    def _send(self, payload: bytes) -> None:
        with self._lock:
            if self._closed:
                return
            import os as _os
            if _os.environ.get("ISS_LOG_RFB_OUT") == "1":
                ctr = getattr(self._cipher, "_enc_ctr", None)
                log.info("TX type=0x%02x len=%d ctr=%s body=%s",
                         payload[0] if payload else 0, len(payload), ctr,
                         payload.hex())
            try:
                # encrypt_and_send holds the cipher lock across both the
                # record-counter bump and the sendall, so input events
                # can't interleave on the wire with the session's
                # dynamic-resolution / post-layout sends on this socket.
                if self._cipher:
                    self._cipher.encrypt_and_send(self._sock, payload)
                else:
                    self._sock.sendall(payload)
                self.tx_pkts += 1
            except RecordTooLarge as e:
                log.warning("input record dropped: %s", e)
            except OSError as e:
                log.debug("input send dropped: %s", e)


class AsyncInputController(InputController):
    """One ordered writer; UI callbacks enqueue without touching the socket.

    Only adjacent moves with the same button mask are replaced. Transitions,
    keys and clipboard records retain their order, before cipher counters exist.
    """
    def __init__(self, *args, **kwargs):
        from collections import deque
        super().__init__(*args, **kwargs)
        self._commands = deque()
        self._ready = threading.Condition()
        self._writer_closed = False
        self.queue_high_water = 0
        self.coalesced_moves = 0
        self._queued_buttons = 0
        self._writer = threading.Thread(target=self._write_loop, name="iss-input-tx", daemon=True)
        self._writer.start()

    def _enqueue(self, kind, value):
        with self._ready:
            if self._writer_closed:
                return
            tail = self._commands[-1] if self._commands else None
            if (kind == "pointer" and tail is not None
                    and tail[0] == kind
                    and tail[1][0] == value[0]):
                self._commands[-1] = (kind, value)
                self.coalesced_moves += 1
            elif (kind == "scroll" and tail is not None and tail[0] == kind
                    and tail[1][:2] == value[:2]
                    and tail[1][2] + value[2] <= _MAX_PENDING_SCROLL_TICKS):
                # Same held mask and direction: one command per gesture
                # instead of two queue entries per tick.
                held, bit, ticks, _x, _y = tail[1]
                self._commands[-1] = (kind, (held, bit, ticks + value[2], value[3], value[4]))
            else:
                if len(self._commands) >= 4096:
                    # A jammed control connection cannot safely lose key/button
                    # transitions. Fail the connection instead of leaving a
                    # permanently held remote button or an unbounded queue.
                    self._writer_closed = True
                    self._commands.clear()
                    try:
                        self._sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    self._ready.notify_all()
                    return
                self._commands.append((kind, value))
                self.queue_high_water = max(self.queue_high_water, len(self._commands))
            self._ready.notify()

    def pointer_event(self, buttons, x, y):
        with self._ready:
            kind = "transition" if buttons != self._queued_buttons else "pointer"
            self._queued_buttons = buttons
            self._enqueue(kind, (buttons, x, y))

    def scroll_event(self, x, y, dx, dy):
        with self._ready:
            held = self._queued_buttons & ~_SCROLL_BITS
            for bit, ticks in _scroll_steps(dx, dy):
                self._enqueue("scroll", (held, bit, ticks, x, y))

    def _send(self, payload):
        self._enqueue("record", payload)

    def _pointer_payload(self, buttons, x, y):
        x, y = max(0, min(self._w-1, int(x))), max(0, min(self._h-1, int(y)))
        if self._cipher is not None:
            return _build_msg10_pointer(self._cipher.cbc_key, buttons, x, y)
        return build_pointer_event(buttons=buttons, x=x, y=y)

    def _write_loop(self):
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._commands or self._writer_closed)
                if not self._commands:
                    return
                batch = [self._commands.popleft() for _ in range(min(64, len(self._commands)))]
            try:
                payloads = []
                for kind, value in batch:
                    if kind == "record":
                        if self._cipher is not None and len(value) > MAX_RECORD_PLAINTEXT:
                            log.warning("input record dropped: %d bytes exceeds the "
                                        "%d-byte control frame limit",
                                        len(value), MAX_RECORD_PLAINTEXT)
                            continue
                        payloads.append(value)
                    elif kind == "scroll":
                        held, bit, ticks, x, y = value
                        press = self._pointer_payload(held | bit, x, y)
                        release = self._pointer_payload(held, x, y)
                        for _ in range(ticks):
                            payloads += (press, release)
                    else:
                        payloads.append(self._pointer_payload(*value))
                with self._lock:
                    if self._closed:
                        return
                    if self._cipher is not None:
                        self._cipher.encrypt_and_send_many(self._sock, payloads)
                    else:
                        self._sock.sendall(b"".join(payloads))
                    self.tx_pkts += len(payloads)
            except Exception as exc:
                # Any failure here (building payloads, encrypting, sending) is
                # fatal for the control stream: records may be partly encrypted
                # or written. Close the socket so the session tears down
                # instead of queueing input to a dead writer thread.
                if isinstance(exc, OSError):
                    log.debug("input writer stopped: %s", exc)
                else:
                    log.exception("input writer failed")
                with self._ready:
                    self._writer_closed = True
                    self._commands.clear()
                try:
                    self._sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                return

    def close(self):
        with self._ready:
            self._writer_closed = True
            self._ready.notify_all()
        if threading.current_thread() is not self._writer:
            self._writer.join(timeout=0.5)
        # Do not wait for a blocked writer's send lock on the UI thread.
        self._closed = True

"""Deterministic synthetic scenes for the blind preference test.

Created: 2026-12-11
Purpose: controlled dimensions real recordings do not cover systematically:
         font-size ladders (sans / serif / dark mono), small coloured and
         low-contrast text (stresses 4:2:0 chroma), small CJK, a slide, a
         spreadsheet and a settings dialog. Each render is a 1920x1080 RGB
         "original" whose interesting part sits inside the centred crop
         (1080p box 660..1260 x 330..750), with plausible surroundings.
Retention: PERMANENT (inputs of blind_ab_scenes.json; regenerated, not stored)
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = {
    "sans": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "sans-bold": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "ui": "/usr/share/fonts/truetype/ubuntu/UbuntuSans[wdth,wght].ttf",
    "serif": "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "mono": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "cjk": "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "cjk-bold": "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
}
W, H = 1920, 1080
BOX = (660, 330, 1260, 750)  # what a centred 800x560 output crop shows
TEXT = ("Quick brown foxes jump over lazy dogs; 0123456789 il1| O0o "
        "rn/m cl/d vv/w {}[]() +-*/= #include <stdio.h> e.g. 3.14159")
CJK = ("屏幕共享的画质取决于编码码率与解码后的放大方法。小号中文字体的笔画细密，"
       "在低码率下最容易模糊、粘连或出现色彩渗出。请比较两侧哪一边更清楚、更接近原文。")


@lru_cache(maxsize=None)
def font(name, size):
    return ImageFont.truetype(FONTS[name], size)


def _canvas(colour=(255, 255, 255)):
    image = Image.new("RGB", (W, H), colour)
    return image, ImageDraw.Draw(image)


def _ladder(name, sizes, fg, bg, line_colours=None):
    image, d = _canvas(bg)
    x0, y = BOX[0] - 340, 40
    for size in sizes:
        d.text((x0 - 90, y), f"{size}px", font=font("sans", 12), fill=(128, 128, 128))
        for k in range(2):
            fill = line_colours[k % len(line_colours)] if line_colours else fg
            d.text((x0, y), TEXT if k == 0 else TEXT[::-1].swapcase(), font=font(name, size), fill=fill)
            y += round(size * 1.35)
        y += 10
    return image


def font_ladder_sans():
    return _ladder("sans", (8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 24, 28), (20, 20, 20), (255, 255, 255))


def font_ladder_serif():
    return _ladder("serif", (9, 10, 11, 12, 13, 14, 16, 18, 20, 24, 28, 32), (30, 30, 30), (250, 248, 240))


def font_ladder_mono_dark():
    return _ladder("mono", (8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 24, 28), None, (30, 32, 40),
                   line_colours=[(220, 220, 220), (255, 160, 90), (120, 200, 255), (150, 230, 140)])


def colour_text():
    image, d = _canvas((245, 245, 245))
    fgs = [(220, 0, 0), (0, 150, 0), (0, 60, 230), (200, 0, 200), (0, 170, 190), (240, 140, 0),
           (0, 0, 0), (150, 150, 150)]
    bgs = [(255, 255, 255), (0, 0, 0), (40, 60, 160), (200, 30, 30), (30, 130, 60), (255, 230, 80),
           (128, 128, 128), (235, 235, 235)]
    cw, ch = 210, 50
    x0, y0 = 120, 60
    for r, bg in enumerate(bgs):
        for c, fg in enumerate(fgs):
            x, y = x0 + c * cw, y0 + r * (ch + 70)
            d.rectangle([x, y, x + cw - 8, y + ch + 60], fill=bg)
            for k, size in enumerate((10, 12, 14)):
                d.text((x + 6, y + 6 + k * 22), "Pixel edge 1lI0O", font=font("sans", size), fill=fg)
    return image


def cjk_small():
    image, d = _canvas((255, 255, 255))
    y = 60
    for size in (10, 11, 12, 13, 14, 16, 18, 20, 24):
        d.text((120, y + 2), f"{size}px", font=font("sans", 12), fill=(140, 140, 140))
        line, x = "", 200
        for k in range(2):
            d.text((x, y), (CJK * 2)[k * 40 : k * 40 + max(20, 1500 // size)],
                   font=font("cjk", size), fill=(25, 25, 25))
            y += round(size * 1.5)
        y += 14
    d.text((200, y + 10), "代码注释：// 计算帧间差异并更新脏区域", font=font("cjk", 14), fill=(0, 110, 0))
    d.text((200, y + 40), "错误：连接超时（重试 3 次后放弃）", font=font("cjk-bold", 14), fill=(200, 0, 0))
    return image


def slide():
    image, d = _canvas()
    top, bottom = np.array([24, 52, 110]), np.array([90, 30, 120])
    t = np.linspace(0, 1, H)[:, None, None]
    gradient = (top * (1 - t) + bottom * t).repeat(W, axis=1).astype(np.uint8)
    image = Image.fromarray(gradient)
    d = ImageDraw.Draw(image)
    d.text((140, 110), "Quarterly Results: Remote Display Quality", font=font("sans-bold", 54), fill=(255, 255, 255))
    d.text((140, 190), "Super-resolution on 600 Kbps desktop streams", font=font("sans", 30), fill=(200, 210, 255))
    bullets = ["Readable 11 pt code at 720p input", "Sharper table borders and thin rules",
               "Colour fringes reduced around red text", "Latency budget: 16 ms per frame"]
    for i, b in enumerate(bullets):
        y = 300 + i * 70
        d.ellipse([150, y + 12, 166, y + 28], fill=(255, 200, 60))
        d.text((190, y), b, font=font("sans", 32), fill=(240, 240, 255))
    for i, h in enumerate((180, 260, 220, 330, 290)):
        x = 1150 + i * 110
        d.rectangle([x, 760 - h, x + 70, 760], fill=(80 + i * 35, 180, 255 - i * 30))
        d.text((x + 10, 770), f"Q{i + 1}", font=font("sans", 22), fill=(230, 230, 230))
    d.text((140, 980), "Confidential draft · page 7", font=font("sans", 18), fill=(170, 170, 200))
    return image


def spreadsheet():
    image, d = _canvas()
    rows, cols, rh, cw = 44, 16, 22, 112
    x0, y0 = 60, 70
    rng = np.random.default_rng(11)
    d.rectangle([0, 0, W, 40], fill=(33, 115, 70))
    d.text((20, 10), "Budget_FY27.xlsx — Sheet1", font=font("ui", 16), fill=(255, 255, 255))
    for c in range(cols):
        x = x0 + 40 + c * cw
        d.rectangle([x, y0, x + cw, y0 + rh], fill=(230, 232, 236), outline=(190, 190, 190))
        d.text((x + cw // 2 - 4, y0 + 4), chr(65 + c), font=font("ui", 12), fill=(60, 60, 60))
    for r in range(rows):
        y = y0 + rh + r * rh
        d.rectangle([x0, y, x0 + 40, y + rh], fill=(230, 232, 236), outline=(190, 190, 190))
        d.text((x0 + 8, y + 4), str(r + 1), font=font("ui", 12), fill=(60, 60, 60))
        for c in range(cols):
            x = x0 + 40 + c * cw
            fill = (255, 255, 255) if r else (221, 235, 247)
            d.rectangle([x, y, x + cw, y + rh], fill=fill, outline=(212, 212, 212))
            if r == 0:
                d.text((x + 6, y + 4), ["Item", "Region", "Q1", "Q2", "Q3", "Q4"][c % 6], font=font("ui", 12), fill=(0, 0, 0))
                continue
            value = rng.normal(2000, 4000)
            text = f"{value:,.2f}" if c > 1 else ("Licence" if c == 0 else "EMEA")
            colour = (192, 0, 0) if c > 1 and value < 0 else (0, 0, 0)
            d.text((x + 6, y + 4), text, font=font("ui", 12), fill=colour)
    sx, sy = x0 + 40 + 7 * cw, y0 + rh + 14 * rh
    d.rectangle([sx, sy, sx + cw, sy + rh], outline=(16, 124, 16), width=2)
    return image


def settings_dialog():
    image, d = _canvas((236, 236, 236))
    d.rectangle([BOX[0] - 260, BOX[1] - 200, BOX[2] + 260, BOX[3] + 160], fill=(250, 250, 250), outline=(200, 200, 200))
    x, y = BOX[0] - 240, BOX[1] - 180
    d.text((x, y), "Display & Sharing Preferences", font=font("sans-bold", 18), fill=(30, 30, 30))
    tabs = ["General", "Video", "Audio", "Network", "Advanced"]
    for i, t in enumerate(tabs):
        tx = x + i * 120
        if i == 1:
            d.rounded_rectangle([tx - 8, y + 34, tx + 92, y + 60], 6, fill=(0, 110, 230))
        d.text((tx, y + 38), t, font=font("ui", 14), fill=(255, 255, 255) if i == 1 else (60, 60, 60))
    labels = [("Enable hardware decoding", True), ("Show statistics overlay", False),
              ("Only re-enhance changed tiles", True), ("Lock 720p evaluation input", False),
              ("Reduce colour fringes on text", True), ("Mirror cursor locally", True)]
    for i, (label, on) in enumerate(labels):
        ly = y + 90 + i * 40
        d.rounded_rectangle([x, ly, x + 36, ly + 20], 10, fill=(52, 199, 89) if on else (200, 200, 200))
        d.ellipse([x + (18 if on else 2), ly + 2, x + (34 if on else 18), ly + 18], fill=(255, 255, 255))
        d.text((x + 50, ly + 2), label, font=font("ui", 13), fill=(30, 30, 30))
        d.text((x + 360, ly + 3), "Recommended" if on else "Off by default", font=font("ui", 11), fill=(150, 150, 150))
    ry = y + 340
    for i, opt in enumerate(["Bilinear", "Bicubic", "EDSR ×2", "QuickSRNet ×2"]):
        cx = x + i * 150
        d.ellipse([cx, ry, cx + 16, ry + 16], outline=(120, 120, 120), width=2)
        if i == 2:
            d.ellipse([cx + 4, ry + 4, cx + 12, ry + 12], fill=(0, 110, 230))
        d.text((cx + 22, ry), opt, font=font("ui", 12), fill=(40, 40, 40))
    for i, icon in enumerate([(230, 70, 60), (60, 160, 230), (250, 190, 40), (120, 200, 90), (160, 90, 220)]):
        ix = x + 620 + (i % 2) * 60
        iy = y + 90 + (i // 2) * 60
        d.rounded_rectangle([ix, iy, ix + 40, iy + 40], 9, fill=icon)
        d.text((ix + 13, iy + 10), "AQWSE"[i], font=font("sans-bold", 16), fill=(255, 255, 255))
    d.text((x, ry + 50), "Low-contrast hint: changes apply after reconnecting the session.",
           font=font("ui", 11), fill=(175, 175, 175))
    d.rounded_rectangle([x + 560, ry + 40, x + 660, ry + 70], 6, fill=(0, 110, 230))
    d.text((x + 590, ry + 46), "Apply", font=font("ui", 14), fill=(255, 255, 255))
    return image


SCENES = {
    "font-ladder-sans": font_ladder_sans,
    "font-ladder-serif": font_ladder_serif,
    "font-ladder-mono-dark": font_ladder_mono_dark,
    "colour-text-matrix": colour_text,
    "cjk-small-ladder": cjk_small,
    "slide-gradient": slide,
    "spreadsheet-grid": spreadsheet,
    "ui-settings-dialog": settings_dialog,
}


def render(name):
    image = SCENES[name]()
    array = np.asarray(image.convert("RGB"))
    assert array.shape == (H, W, 3)
    return array

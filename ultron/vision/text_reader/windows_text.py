"""Text drawn by Windows itself, the two older ways: GDI (classic programs) and GDI+ (older .NET programs).

Both snap letters to whole pixels, so small text gets uneven gaps and narrow spaces. Qt, browsers and newer programs
(DirectWrite) don't, so our practice needs all three. These are plain calls into gdi32 and gdiplus, which are part of
Windows: nothing is installed and no window is opened."""
from __future__ import annotations

import ctypes
from ctypes import wintypes

import numpy as np

WIDE, TALL = 2600, 260                       # the drawing board, in pixels
CLEARTYPE, SMOOTH, ROUGH = 5, 4, 3           # GDI: coloured edges, grey edges, no smoothing
MOST_FONTS = 300                             # kept ready; Windows allows a program 10,000 things of this kind


class _Metric(ctypes.Structure):
    _fields_ = [(n, wintypes.LONG) for n in ("height", "ascent", "descent", "internal", "external", "average", "widest", "weight", "overhang", "dx", "dy")] + [
        (n, wintypes.WCHAR) for n in ("first", "last", "default", "break_")] + [(n, ctypes.c_byte) for n in ("italic", "underlined", "struck", "pitch", "charset")]


class _Header(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("width", wintypes.LONG), ("height", wintypes.LONG), ("planes", wintypes.WORD), ("bits", wintypes.WORD),
                ("compression", wintypes.DWORD), ("image", wintypes.DWORD), ("xper", wintypes.LONG), ("yper", wintypes.LONG), ("used", wintypes.DWORD), ("important", wintypes.DWORD)]


class _RectF(ctypes.Structure):
    _fields_ = [(n, ctypes.c_float) for n in ("x", "y", "w", "h")]


class _Startup(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("callback", ctypes.c_void_p), ("no_thread", wintypes.BOOL), ("no_codecs", wintypes.BOOL)]


class Gdi:
    """As in Notepad's old menus, message boxes and most classic programs. One drawing board, used again and again."""

    def __init__(self):
        g, handle = ctypes.WinDLL("gdi32"), ctypes.c_void_p
        for name, back, *takes in (
                ("CreateCompatibleDC", handle, handle), ("CreateDIBSection", handle, handle, handle, wintypes.UINT, handle, handle, wintypes.DWORD),
                ("CreateFontW", handle, *[ctypes.c_int] * 5, *[wintypes.DWORD] * 8, wintypes.LPCWSTR), ("SelectObject", handle, handle, handle),
                ("GetStockObject", handle, ctypes.c_int), ("DeleteObject", wintypes.BOOL, handle),
                ("SetTextColor", wintypes.DWORD, handle, wintypes.DWORD), ("SetBkMode", ctypes.c_int, handle, ctypes.c_int), ("SetTextAlign", wintypes.UINT, handle, wintypes.UINT),
                ("TextOutW", wintypes.BOOL, handle, ctypes.c_int, ctypes.c_int, wintypes.LPCWSTR, ctypes.c_int), ("GetTextMetricsW", wintypes.BOOL, handle, handle),
                ("GetTextFaceW", ctypes.c_int, handle, ctypes.c_int, wintypes.LPWSTR), ("GetTextExtentPoint32W", wintypes.BOOL, handle, wintypes.LPCWSTR, ctypes.c_int, handle)):
            call = getattr(g, name)
            call.restype, call.argtypes = back, takes
        self.g, self.dc = g, g.CreateCompatibleDC(None)
        head, bits = _Header(ctypes.sizeof(_Header), WIDE, -TALL, 1, 32), handle()
        self.bitmap = g.CreateDIBSection(self.dc, ctypes.byref(head), 0, ctypes.byref(bits), None, 0)
        if not self.bitmap:
            raise OSError("Windows gave no drawing board")
        g.SelectObject(self.dc, self.bitmap)
        self.board = np.ctypeslib.as_array(ctypes.cast(bits, ctypes.POINTER(ctypes.c_uint8)), (TALL, WIDE, 4))
        self.fonts: dict = {}
        g.SetBkMode(self.dc, 1)                          # letters only, no box behind them
        g.SetTextAlign(self.dc, 24)                      # y is the line the letters stand on

    def font(self, name: str, px: int, bold: bool, italic: bool, quality: int):
        """(font, ascent, descent), or None when Windows would quietly use another font."""
        key = (name, px, bold, italic, quality)
        if key not in self.fonts:
            if len(self.fonts) >= MOST_FONTS:
                self.g.SelectObject(self.dc, self.g.GetStockObject(13))
                for f in self.fonts.values():
                    if f:
                        self.g.DeleteObject(f[0])
                self.fonts.clear()
            f = self.g.CreateFontW(-px, 0, 0, 0, 700 if bold else 400, int(italic), 0, 0, 1, 0, 0, quality, 0, name)
            before = self.g.SelectObject(self.dc, f)
            m, face = _Metric(), ctypes.create_unicode_buffer(64)
            self.g.GetTextMetricsW(self.dc, ctypes.byref(m))
            self.g.GetTextFaceW(self.dc, 64, face)
            if face.value.lower() == name.lower():
                self.fonts[key] = f, m.ascent, m.descent
            else:
                self.g.SelectObject(self.dc, before)
                self.g.DeleteObject(f)
                self.fonts[key] = None
        return self.fonts[key]

    def draw(self, text: str, name: str, px: int, bold: bool = False, italic: bool = False, ink=(0, 0, 0), back=(255, 255, 255), quality: int = CLEARTYPE):
        """(picture, the row the letters stand on), or None: the font isn't there, or the text doesn't fit."""
        f = self.font(name, px, bold, italic, quality)
        if not f:
            return None
        self.g.SelectObject(self.dc, f[0])
        size = wintypes.SIZE()
        self.g.GetTextExtentPoint32W(self.dc, text, len(text), ctypes.byref(size))
        edge = px + 4
        w, h, base = size.cx + 2 * edge, f[1] + f[2] + 2 * edge, edge + f[1]
        if w > WIDE or h > TALL:
            return None
        self.g.GdiFlush()
        self.board[:h, :w, :3] = back[::-1]
        self.g.SetTextColor(self.dc, ink[0] | ink[1] << 8 | ink[2] << 16)
        self.g.TextOutW(self.dc, edge, base, text, len(text))
        self.g.GdiFlush()
        return self.board[:h, :w, 2::-1].copy(), base


class GdiPlus:
    """As in the labels of older .NET programs."""

    def __init__(self):
        g = self.g = ctypes.WinDLL("gdiplus")
        token = ctypes.c_void_p()
        self._ok(g.GdiplusStartup(ctypes.byref(token), ctypes.byref(_Startup(1)), None))
        self.board = np.zeros((TALL, WIDE, 4), np.uint8)
        self.image, self.on = ctypes.c_void_p(), ctypes.c_void_p()
        self._ok(g.GdipCreateBitmapFromScan0(WIDE, TALL, WIDE * 4, 0x22009, ctypes.c_void_p(self.board.ctypes.data), ctypes.byref(self.image)))
        self._ok(g.GdipGetImageGraphicsContext(self.image, ctypes.byref(self.on)))
        self.fonts: dict = {}

    @staticmethod
    def _ok(status: int) -> None:
        if status:
            raise OSError(f"GDI+ said {status}")

    def font(self, name: str, px: float, bold: bool, italic: bool):
        """(font, family, ascent in pixels), or None when the font isn't there or has no such style."""
        key = (name, px, bold, italic)
        if key not in self.fonts:
            if len(self.fonts) >= MOST_FONTS:
                for f in self.fonts.values():
                    if f:
                        self.g.GdipDeleteFont(f[0])
                        self.g.GdipDeleteFontFamily(f[1])
                self.fonts.clear()
            family, f, style = ctypes.c_void_p(), ctypes.c_void_p(), int(bold) + 2 * int(italic)
            self.fonts[key] = None
            if not self.g.GdipCreateFontFamilyFromName(ctypes.c_wchar_p(name), None, ctypes.byref(family)):
                if self.g.GdipCreateFont(family, ctypes.c_float(px), style, 2, ctypes.byref(f)):
                    self.g.GdipDeleteFontFamily(family)
                else:
                    up, em = ctypes.c_uint16(), ctypes.c_uint16()
                    self.g.GdipGetCellAscent(family, style, ctypes.byref(up))
                    self.g.GdipGetEmHeight(family, style, ctypes.byref(em))
                    self.fonts[key] = f, family, px * up.value / max(em.value, 1)
        return self.fonts[key]

    def draw(self, text: str, name: str, px: float, bold: bool = False, italic: bool = False, ink=(0, 0, 0), back=(255, 255, 255), hint: int = 0):
        """(picture, the row the letters stand on), or None: the font isn't there, or the text doesn't fit."""
        f = self.font(name, px, bold, italic)
        if not f:
            return None
        g, edge, box, say = self.g, int(px) + 4, _RectF(), ctypes.c_wchar_p(text)
        self._ok(g.GdipSetTextRenderingHint(self.on, hint))
        self._ok(g.GdipMeasureString(self.on, say, -1, f[0], ctypes.byref(_RectF(0, 0, 0, 0)), None, ctypes.byref(box), None, None))
        w, h = int(box.w) + 2 * edge, int(box.h) + 2 * edge
        if w > WIDE or h > TALL:
            return None
        brush = ctypes.c_void_p()
        self.board[:h, :w, :3] = back[::-1]
        self._ok(g.GdipCreateSolidFill(ctypes.c_uint32(0xFF000000 | ink[0] << 16 | ink[1] << 8 | ink[2]), ctypes.byref(brush)))
        self._ok(g.GdipDrawString(self.on, say, -1, f[0], ctypes.byref(_RectF(edge, edge, 0, 0)), None, brush))
        g.GdipDeleteBrush(brush)
        g.GdipFlush(self.on, 1)
        return self.board[:h, :w, 2::-1].copy(), int(round(edge + f[2]))


def ink_box(picture: np.ndarray, back) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) of what was drawn, or None when nothing shows."""
    there = np.abs(picture.astype(np.int16) - np.array(back, np.int16)).max(2) > 40
    if not there.any():
        return None
    ys, xs = np.flatnonzero(there.any(1)), np.flatnonzero(there.any(0))
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1

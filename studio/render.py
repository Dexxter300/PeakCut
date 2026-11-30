"""Turns a time range into a vertical clip: 9:16 layout, bouncy word captions, hook title, cover."""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import config, montage, roman
from .media import NO_WINDOW, run

W, H = config.OUT_W, config.OUT_H

# ASS colours are &HBBGGRR. `size` is the ASS font size (line height); _Font turns it into real pixels.
STYLES = {
    "bounce": {"label": "Bounce", "font": "Poppins ExtraBold", "size": 132, "base": "FFFFFF", "active": "00F0FF",
               "strong": "FFFFFF", "outline": 7, "pop": 112, "upper": True, "per": 3},
    "hype": {"label": "Hype", "font": "Anton", "size": 152, "base": "FFFFFF", "active": "3C3CFF",
             "strong": "00D7FF", "outline": 7, "pop": 114, "upper": True, "per": 2},
    "clean": {"label": "Clean", "font": "Poppins ExtraBold", "size": 100, "base": "FFFFFF", "active": "6BD7FF",
              "strong": "FFFFFF", "outline": 5, "pop": 106, "upper": False, "per": 4},
    # Yellow words with a heavy black outline, one or two at a time: the look of the "facecam on top" clips.
    "yellow": {"label": "Yellow", "font": "Poppins ExtraBold", "size": 150, "base": "1ADEFF", "active": "1ADEFF",
               "strong": "1ADEFF", "outline": 14, "pop": 108, "upper": True, "per": 1},
}
HOOK = {"font": "Poppins ExtraBold", "size": 96, "ink": "14100E", "box": "FFFFFF", "pad_x": 36, "pad_y": 22, "radius": 26,
        "max_w": 900}
FONT_FILES = {"Poppins ExtraBold": "Poppins-ExtraBold.ttf", "Anton": "Anton-Regular.ttf", "Archivo Black": "ArchivoBlack-Regular.ttf"}
CAP_MAX_W = 960   # captions never run wider than this, whatever is said


class _Font:
    """Measures text exactly as the renderer will draw it, so every word can be placed by hand: the highlighted
    word can grow without pushing its neighbours, and the heading box fits its text."""
    _cache: dict = {}

    def __init__(self, name):
        import struct
        path = Path(__file__).resolve().parent / "fonts" / FONT_FILES.get(name, FONT_FILES["Poppins ExtraBold"])
        d = path.read_bytes()
        tables = {}
        for i in range(struct.unpack(">H", d[4:6])[0]):
            tag, _, off, _ = struct.unpack(">4sIII", d[12 + 16 * i: 28 + 16 * i])
            tables[tag] = off
        self.upm = struct.unpack(">H", d[tables[b"head"] + 18: tables[b"head"] + 20])[0]
        o = tables[b"OS/2"]
        self.asc, self.desc = struct.unpack(">HH", d[o + 74: o + 78])      # what the renderer sizes the font by
        self.cap = struct.unpack(">h", d[o + 88: o + 90])[0] or int(self.upm * 0.7)
        self.path = str(path)
        self._pil = {}

    @classmethod
    def get(cls, name):
        if name not in cls._cache:
            cls._cache[name] = cls(name)
        return cls._cache[name]

    def em(self, size):
        return size * self.upm / (self.asc + self.desc)

    def width(self, text, size):
        """Pixels wide at this ASS size."""
        try:
            from PIL import ImageFont
            if "f" not in self._pil:
                self._pil["f"] = ImageFont.truetype(self.path, 200)
            return self._pil["f"].getlength(text) * self.em(size) / 200
        except Exception:  # noqa: BLE001 - no measuring library: a fair estimate keeps clips rendering
            return len(text) * self.em(size) * 0.62

    def cap_shift(self, size):
        """How far below the anchor the middle of a capital letter sits when text is centred on a point."""
        return ((self.asc - self.desc) / 2 - self.cap / 2) * size / (self.asc + self.desc)


CAPTION_LEAD = 0.0  # measured: word stamps are within 0.15 s of the voice, so no shift is needed
def install_fonts():
    """Copy the bundled caption fonts next to the data, so captions look the same on every machine and server."""
    src = Path(__file__).resolve().parent / "fonts"
    for f in src.glob("*.ttf"):
        if not (config.FONTS_DIR / f.name).exists():
            shutil.copyfile(f, config.FONTS_DIR / f.name)


LAYOUTS = {"blur": "Full frame + blurred fill", "zoom": "Zoomed in + blurred fill", "crop": "Fill the screen (centre crop)",
           "left": "Fill the screen, keep the left side", "right": "Fill the screen, keep the right side",
           "fit": "Full frame on black", "split": "Split screen: left half on top, right half below (two people)",
           "gameplay": "Gameplay fills the screen, facecam in the corner",
           "camtop": "Facecam on top, gameplay below, heading on a black bar"}
_FILLS = ("crop", "left", "right", "gameplay")      # layouts where the picture covers the whole frame


def _ts(t):
    t = max(0.0, t)
    h, m = int(t // 3600), int(t % 3600 // 60)
    return f"{h}:{m:02d}:{t % 60:05.2f}"


def _clean(text):
    return re.sub(r"[\x00-\x1f\x7f]+", " ", re.sub(r"[{}\\]", "", str(text))).strip()


def _key(word):
    return re.sub(r"[^a-z0-9']", "", word.lower())


def _groups(words, per):
    out, cur = [], []
    for w in words:
        if cur and (len(cur) >= per or sum(len(x["w"]) for x in cur) + len(w["w"]) > 16
                    or w["s"] - cur[-1]["e"] > 0.45 or cur[-1]["w"][-1:] in ".?!"):
            out.append(cur)
            cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    return out


def geometry(src_w, src_h, layout):
    """Where the video sits in the 1080x1920 frame, and where hook and captions go."""
    if src_h >= src_w and layout != "crop":
        layout = "crop"  # already vertical or square: nothing to gain from a blurred fill
    if layout not in LAYOUTS:
        layout = "blur"
    if layout in ("blur", "fit"):
        fg_h = min(H, int(round(W * src_h / src_w / 2)) * 2)
    elif layout == "zoom":
        fg_h = 1000
    else:
        fg_h = H
    top = (H - fg_h) // 2
    if layout in _FILLS:
        return layout, fg_h, 300, 1380
    if layout == "split":
        return layout, fg_h, 230, H // 2        # captions sit on the line between the two people
    if layout == "camtop":
        return layout, fg_h, CAM_BAR // 2, CAM_BAR + CAM_H     # heading in the bar, captions on the seam
    return layout, fg_h, max(230, top - 190), min(1640, top + fg_h + 180)


def _hook_events(hook, dur, y):
    """The heading: dark text in a white rounded box that fits it, on one line or two balanced ones."""
    f, size = _Font.get(HOOK["font"]), HOOK["size"]
    words = hook.split()
    if not words:
        return []
    lines = [" ".join(words)]
    if f.width(lines[0], size) > HOOK["max_w"] and len(words) > 1:      # two lines, split where they come out most even
        cut = min(range(1, len(words)), key=lambda i: max(f.width(" ".join(words[:i]), size), f.width(" ".join(words[i:]), size)))
        lines = [" ".join(words[:cut]), " ".join(words[cut:])]
    widest = max(f.width(l, size) for l in lines)
    if widest > HOOK["max_w"]:
        size = max(40, int(size * HOOK["max_w"] / widest))
        widest = max(f.width(l, size) for l in lines)
    line_h = f.em(size) * 1.16
    bw, bh = widest + 2 * HOOK["pad_x"], line_h * len(lines) + 2 * HOOK["pad_y"]
    x0, y0, r = (W - bw) / 2, y - bh / 2, min(HOOK["radius"], bh / 2)
    x1, y1 = x0 + bw, y0 + bh
    n = lambda v: f"{v:.0f}"                                                         # noqa: E731
    box = (f"m {n(x0 + r)} {n(y0)} l {n(x1 - r)} {n(y0)} b {n(x1)} {n(y0)} {n(x1)} {n(y0)} {n(x1)} {n(y0 + r)} "
           f"l {n(x1)} {n(y1 - r)} b {n(x1)} {n(y1)} {n(x1)} {n(y1)} {n(x1 - r)} {n(y1)} "
           f"l {n(x0 + r)} {n(y1)} b {n(x0)} {n(y1)} {n(x0)} {n(y1)} {n(x0)} {n(y1 - r)} "
           f"l {n(x0)} {n(y0 + r)} b {n(x0)} {n(y0)} {n(x0)} {n(y0)} {n(x0 + r)} {n(y0)}")
    span = f"{_ts(0)},{_ts(dur)}"
    ev = [f"Dialogue: 3,{span},Hook,,0,0,0,,{{\\an7\\pos(0,0)\\fad(160,0)\\c&H{HOOK['box']}&\\p1}}{box}{{\\p0}}"]
    for i, line in enumerate(lines):
        cy = y - line_h * (len(lines) - 1) / 2 + i * line_h - f.cap_shift(size)
        ev.append(f"Dialogue: 4,{span},Hook,,0,0,0,,{{\\an5\\pos({W // 2},{cy:.0f})\\fad(160,0)\\fs{size}}}{line}")
    return ev


def build_ass(words, start, end, hook, style_name, highlight, hook_y, cap_y) -> str:
    st = STYLES.get(style_name, STYLES["bounce"])
    words = [dict(w, s=w["s"] - CAPTION_LEAD, e=w["e"] - CAPTION_LEAD) for w in words]
    strong = {_key(h) for h in highlight if _key(h)}
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{st['font']},{st['size']},&H00{st['base']},&H00{st['base']},&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,{st['outline']},0,5,0,0,0,1
Style: Hook,{HOOK['font']},{HOOK['size']},&H00{HOOK['ink']},&H00{HOOK['ink']},&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    dur = end - start
    ev = _hook_events(_clean(hook), dur, hook_y)
    f = _Font.get(st["font"])
    inside = [dict(w, w=_clean(w["w"])) for w in words if w["s"] >= start - 0.05 and w["s"] < end]
    inside = sorted((w for w in inside if w["w"]), key=lambda w: w["s"])
    for i, w in enumerate(inside[:-1]):
        w["e"] = max(w["s"], min(w["e"], inside[i + 1]["s"]))
    groups = _groups(inside, st["per"])
    for gi, g in enumerate(groups):
        g_start = max(0.0, g[0]["s"] - start)
        g_end = min(g[-1]["e"] + 0.25, groups[gi + 1][0]["s"] if gi + 1 < len(groups) else end) - start
        if g_end - g_start < 0.02:
            continue
        texts = []
        for x in g:
            t = re.sub(r"[.,;:]+$", "", x["w"])
            texts.append(t.upper() if st["upper"] else t)
        if not all(roman.drawable(t) for t in texts):
            # A script the caption font cannot draw (Japanese, Thai, Chinese...): its words cannot be measured, so
            # they are not placed one by one. The line is drawn whole and centred, in a font the system has for it.
            line = " ".join(texts)
            fs = max(44, min(int(st["size"] * 0.7), int(1500 / max(1, len(line)) * 1.6)))
            ev.append(f"Dialogue: 1,{_ts(g_start)},{_ts(g_end)},Cap,,60,60,0,,{{\\an5\\pos({W // 2},{cap_y:.0f})\\q0\\fs{fs}}}{line}")
            continue
        size = st["size"]
        gap = f.width("n n", size) - 2 * f.width("n", size) + (2 * st["outline"] + 6) * size / st["size"]   # a space, plus room for both outlines
        total = sum(f.width(t, size) for t in texts) + gap * (len(texts) - 1)
        if total > CAP_MAX_W:                                  # a long phrase: shrink it to fit, never run off the frame
            size = max(36, int(size * CAP_MAX_W / total))
            gap = f.width("n n", size) - 2 * f.width("n", size) + (2 * st["outline"] + 6) * size / st["size"]   # a space, plus room for both outlines
            total = sum(f.width(t, size) for t in texts) + gap * (len(texts) - 1)
        cy = cap_y - f.cap_shift(size)
        x = (W - total) / 2
        p = st["pop"]
        for i, (w, t) in enumerate(zip(g, texts)):
            wd = f.width(t, size)
            p = max(104, min(st["pop"], 100 + int(2200 / max(wd, 1))))   # long words grow less, so they never touch their neighbours
            pos = f"\\an5\\pos({x + wd / 2:.0f},{cy:.0f})\\fs{size}"
            x += wd + gap
            a = max(g_start, w["s"] - start)
            b = (g[i + 1]["s"] - start) if i + 1 < len(g) else g_end
            base = st["strong"] if _key(w["w"]) in strong else st["base"]
            if a - g_start >= 0.02:                                                   # waiting to be said
                ev.append(f"Dialogue: 1,{_ts(g_start)},{_ts(a)},Cap,,0,0,0,,{{{pos}\\c&H{base}&}}{t}")
            if b - a >= 0.02:                                                         # being said: colour and a quick pop, in front
                ev.append(f"Dialogue: 2,{_ts(a)},{_ts(b)},Cap,,0,0,0,,{{{pos}\\c&H{st['active']}&\\fscx94\\fscy94"
                          f"\\t(0,90,\\fscx{p}\\fscy{p})\\t(90,200,\\fscx{p - 5}\\fscy{p - 5})}}{t}")
            if g_end - b >= 0.02:                                                     # said
                ev.append(f"Dialogue: 1,{_ts(b)},{_ts(g_end)},Cap,,0,0,0,,{{{pos}\\c&H{base}&\\fscx{p - 5}\\fscy{p - 5}"
                          f"\\t(0,90,\\fscx100\\fscy100)}}{t}")
    return head + "\n".join(ev) + "\n"


PIP_W = 380            # how wide the facecam is in the 1080-wide frame
PIP_MARGIN = 26


CAM_BAR = 300          # the black bar at the top of the "camtop" layout, which holds the heading
CAM_H = 800            # the webcam below it: full width, its sides trimmed so the person fills it
GAME_H = H - CAM_BAR - CAM_H


def _cam_box(facecam, src_w, src_h, aspect=W / CAM_H):
    """The webcam's box cut to the shape it is shown in, around its middle and inside the frame, so it fills the
    full width without being stretched. A wide webcam loses its sides (the room), never the person."""
    fx, fy, fw, fh = (float(v) for v in facecam)
    cx, cy = fx + fw / 2, fy + fh / 2
    if fw / fh > aspect:
        fw = fh * aspect
    else:
        fh = fw / aspect
    if src_w and src_h:
        scale = min(1.0, src_w / fw, src_h / fh)
        fw, fh = fw * scale, fh * scale
        cx = min(max(cx, fw / 2), src_w - fw / 2)
        cy = min(max(cy, fh / 2), src_h - fh / 2)
    even = lambda v: max(2, int(v) // 2 * 2)                                       # noqa: E731
    return even(fw), even(fh), even(cx - fw / 2), even(cy - fh / 2)


def _game_window(facecam, src_w, src_h) -> str:
    """The part of the stream shown as the game, under the webcam. The webcam (and whatever sits beside it, often
    the chat) is left out: a webcam at the top means the game is taken from below it, when that keeps most of the
    picture; otherwise the window is moved sideways just clear of the webcam's corner."""
    a = W / GAME_H
    fx, fy, fw, fh = (int(v) for v in facecam)
    y0, y1 = 0, src_h
    if fy + fh <= src_h / 2 and src_h - (fy + fh) >= 0.6 * src_h:
        y0 = fy + fh                       # webcam along the top
    elif fy >= src_h / 2 and fy >= 0.6 * src_h:
        y1 = fy                            # webcam along the bottom
    h = (y1 - y0) // 2 * 2
    ww = min(src_w, int(h * a)) // 2 * 2
    h = min(h, int(ww / a)) // 2 * 2
    x0 = (src_w - ww) // 2
    if y0 == 0 and y1 == src_h:            # the webcam is still in the rows: keep it out sideways
        if fx + fw / 2 < src_w / 2 and x0 < fx + fw:
            x0 = min(fx + fw, src_w - ww)
        elif fx + fw / 2 >= src_w / 2 and x0 + ww > fx:
            x0 = max(0, fx - ww)
    return f"crop={ww}:{h}:{x0 // 2 * 2}:{y0 // 2 * 2},scale={W}:{GAME_H}"


def _filter(layout, fg_h, facecam=None, src_w=0, src_h=0):
    if layout == "camtop":
        bar = f"pad={W}:{H}:0:{CAM_BAR}:black,setsar=1[v0];"
        if facecam and len(facecam) == 4 and facecam[2] > 8 and facecam[3] > 8:
            cw, ch, cx, cy = _cam_box(facecam, src_w, src_h)
            game = f"scale={W}:{GAME_H}:force_original_aspect_ratio=increase,crop={W}:{GAME_H}"
            if src_w and src_h:
                game = _game_window(facecam, src_w, src_h)
            return (f"[0:v]fps={config.OUT_FPS},split=2[g][c];"
                    f"[c]crop={cw}:{ch}:{cx}:{cy},scale={W}:{CAM_H},setsar=1[cam];"
                    f"[g]{game},setsar=1[gm];"
                    f"[cam][gm]vstack," + bar)
        # No webcam found: the game fills everything under the bar.
        return (f"[0:v]fps={config.OUT_FPS},scale={W}:{H - CAM_BAR}:force_original_aspect_ratio=increase,"
                f"crop={W}:{H - CAM_BAR}," + bar)
    if layout == "gameplay" and facecam:
        # The game fills the screen, and the webcam sits in the top corner of it, so a viewer sees
        # the play and the face at the same time.
        fx, fy, fw, fh = (int(v) for v in facecam)
        if fw > 8 and fh > 8:
            pip_h = max(2, int(round(PIP_W * fh / fw)))
            return (f"[0:v]fps={config.OUT_FPS},split=2[base][fc];"
                    f"[base]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1[b];"
                    f"[fc]crop={fw}:{fh}:{fx}:{fy},scale={PIP_W}:{pip_h},setsar=1[p];"
                    f"[b][p]overlay={W - PIP_W - PIP_MARGIN}:{PIP_MARGIN}[v0];")
    fill = f"[0:v]fps={config.OUT_FPS},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"
    if layout == "crop" or (layout == "gameplay" and not facecam):
        return fill + ",setsar=1[v0];"
    if layout == "left":
        return fill + ":0:0,setsar=1[v0];"
    if layout == "right":
        return fill + ":in_w-out_w:0,setsar=1[v0];"
    if layout == "fit":
        return f"[0:v]fps={config.OUT_FPS},scale={W}:{fg_h},pad={W}:{H}:0:(oh-ih)/2:black,setsar=1[v0];"
    if layout == "split":
        half = f"scale={W}:{H // 2}:force_original_aspect_ratio=increase,crop={W}:{H // 2}"
        return (f"[0:v]fps={config.OUT_FPS},split=2[l][r];[l]crop=iw/2:ih:0:0,{half}[t];"
                f"[r]crop=iw/2:ih:iw/2:0,{half}[u];[t][u]vstack,setsar=1[v0];")
    return (f"[0:v]fps={config.OUT_FPS},split=2[a][b];"
            f"[a]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=6:2,"
            f"scale={W}:{H},eq=brightness=-0.14:saturation=1.15[bg];"
            f"[b]scale={W}:{fg_h}:force_original_aspect_ratio=increase,crop={W}:{fg_h}[fg];"
            f"[bg][fg]overlay=0:(H-h)/2,setsar=1[v0];")


def _hook_y(layout, hook_y, facecam=None):
    """Where the heading goes. In the gameplay layout the webcam sits in the top corner, so a heading
    across the top would run under it: it goes just below the picture instead."""
    if layout == "gameplay" and facecam and len(facecam) == 4 and facecam[2] > 8:
        return PIP_MARGIN + int(round(PIP_W * facecam[3] / facecam[2])) + 32
    return hook_y


EMOJI_FONTS = ["C:/Windows/Fonts/seguiemj.ttf", "/System/Library/Fonts/Apple Color Emoji.ttc",
               "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf", "/usr/share/fonts/noto/NotoColorEmoji.ttf",
               "/usr/share/fonts/google-noto-emoji/NotoColorEmoji.ttf"]
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\u2300-\u23FF\uFE0F\u200D\u20E3\u3030\u303D\u3297\u3299]+")


def _emoji_glyph(text: str, height: int):
    """One emoji (or a joined sequence) as a colour picture `height` pixels tall, or None when this machine has no
    colour emoji font. Bitmap emoji fonts only open at their own size, so the glyph is drawn there and scaled."""
    from PIL import Image, ImageDraw, ImageFont
    for path in EMOJI_FONTS:
        if not Path(path).is_file():
            continue
        for size in (height, 109, 160, 137, 96, 64):
            try:
                font = ImageFont.truetype(path, size)
            except OSError:
                continue
            try:
                box = font.getbbox(text, embedded_color=True)
            except Exception:  # noqa: BLE001
                box = font.getbbox(text)
            gw, gh = max(1, box[2] - box[0]), max(1, box[3] - box[1])
            img = Image.new("RGBA", (gw + 4, gh + 4), (0, 0, 0, 0))
            ImageDraw.Draw(img).text((2 - box[0], 2 - box[1]), text, font=font, embedded_color=True)
            bbox = img.getbbox()
            if not bbox:
                break
            img = img.crop(bbox)
            return img.resize((max(1, round(img.width * height / img.height)), height), Image.LANCZOS)
    return None


def hook_picture(hook: str, out: Path) -> tuple[int, int]:
    """The camtop heading as a PNG: dark capitals in a white rounded box, one line or two balanced ones, emoji in
    colour. Sized to sit inside the black bar. Returns its width and height."""
    from PIL import Image, ImageDraw, ImageFont
    text = " ".join(_clean(hook).upper().split())
    text = " ".join(w for w in text.split() if not _EMOJI.fullmatch(w) or _emoji_glyph(w, 40) is not None)   # no font for it: left out
    font_path = Path(__file__).resolve().parent / "fonts" / FONT_FILES["Poppins ExtraBold"]
    max_w, max_h, pad_x, pad_y = 880, CAM_BAR - 50, 40, 22

    def runs(line):
        """The line cut into plain text and emoji, which are drawn with different fonts."""
        out, pos = [], 0
        for m in _EMOJI.finditer(line):
            if m.start() > pos:
                out.append(("t", line[pos:m.start()]))
            out.append(("e", m.group(0)))
            pos = m.end()
        if pos < len(line):
            out.append(("t", line[pos:]))
        return out

    glyphs = {}

    def glyph(r, px):
        if (r, px) not in glyphs:
            glyphs[(r, px)] = _emoji_glyph(r, int(px * 1.02))
        return glyphs[(r, px)]

    def measure(line, font, px):
        return sum(font.getlength(r) if k == "t" else (glyph(r, px).width + px * 0.16 if glyph(r, px) else 0)
                   for k, r in runs(line))

    words = text.split()
    for px in range(86, 38, -2):
        font = ImageFont.truetype(str(font_path), px)
        lines = [text]
        if measure(text, font, px) > max_w and len(words) > 1:
            cut = min(range(1, len(words)), key=lambda i: max(measure(" ".join(words[:i]), font, px),
                                                              measure(" ".join(words[i:]), font, px)))
            lines = [" ".join(words[:cut]), " ".join(words[cut:])]
        asc, desc = font.getmetrics()
        line_h = int(px * 1.18)
        widest = max(measure(l, font, px) for l in lines)
        if widest <= max_w and line_h * len(lines) + 2 * pad_y <= max_h:
            break
    bw, bh = int(widest + 2 * pad_x), int(line_h * len(lines) + 2 * pad_y)
    img = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, bw - 1, bh - 1), radius=min(30, bh // 3), fill=(255, 255, 255, 255))
    cap = px * 0.70                                  # a capital's height, for centring the line by eye
    for i, line in enumerate(lines):
        x = (bw - measure(line, font, px)) / 2
        mid = pad_y + line_h * i + line_h / 2
        for k, r in runs(line):
            if k == "t":
                d.text((x, mid + cap / 2), r, font=font, fill=(14, 16, 20, 255), anchor="ls")
                x += font.getlength(r)
            else:
                g = glyph(r, px)
                if g is not None:
                    img.alpha_composite(g, (int(x + px * 0.08), int(mid - g.height / 2)))
                    x += g.width + px * 0.16
    img.save(out)
    return bw, bh


_qsv_ok = None
RENDER_SECONDS = 600      # one clip's video encode; far beyond normal, so a frozen encoder is stopped, not waited on


def render_clip(src: Path, out_dir: Path, name: str, clip: dict, words: list, src_w: int, src_h: int) -> dict:
    """Writes <name>.mp4, <name>.jpg and <name>.ass into out_dir. Returns file names."""
    out_dir.mkdir(parents=True, exist_ok=True)
    start, end = clip["start"], clip["end"]
    layout, fg_h, hook_y, cap_y = geometry(src_w, src_h, clip.get("layout", "blur"))
    face = clip.get("facecam")
    if layout == "gameplay" and not (face and len(face) == 4):
        layout = "crop"     # no webcam found: the game fills the screen, which is still the right shape
    hook_y = _hook_y(layout, hook_y, face)
    hook = clip.get("hook", "")
    # In the camtop layout the heading is drawn as a picture, so it can carry an emoji in colour: the caption
    # renderer draws emoji as empty boxes.
    picture_hook = layout == "camtop" and bool(_clean(hook))
    highlight = list(clip.get("highlight_words", []))
    # Smart edit (studio/montage.py): pauses cut out, punch-in zooms, a slow replay of the payoff. The plan's pieces
    # are joined into one edited file first, and the clip is then made from that file, start to end, exactly as
    # before; the captions are moved onto the edited time.
    plan = clip.get("edit") if clip.get("smart_edit", True) else None
    segs = None
    if plan and montage.has_effect(plan):
        segs = montage.timeline(plan, start, end)
        words = montage.map_words(segs, words)
        highlight += [w for w in plan.get("emphasis") or [] if w not in highlight]
        start, end = 0.0, round(montage.total_len(segs), 3)
    ass = build_ass(words if clip.get("captions", True) else [], start, end, "" if picture_hook else hook,
                    clip.get("style", "bounce"), highlight, hook_y, cap_y)
    # The clip is made in a short work folder and moved into place afterwards. The caption step of ffmpeg cannot
    # open files whose full path is longer than 260 characters on Windows, which a data folder deep inside other
    # folders easily reaches. Inside the work folder every name is short and relative (a drive colon would also
    # break the filter syntax).
    work = Path(tempfile.mkdtemp(prefix="pk"))
    try:
        # The title and description are also written into the file itself, for any place that reads them from it.
        meta = {"title": clip.get("title") or "", "description": clip.get("description") or "", "comment": clip.get("description") or ""}
        overlay = None
        if picture_hook:
            try:
                overlay = hook_picture(hook, work / "hook.png")
            except Exception:  # noqa: BLE001 - no picture: the heading is drawn by the caption renderer instead
                ass = build_ass(words if clip.get("captions", True) else [], start, end, hook, clip.get("style", "bounce"),
                                highlight, hook_y, cap_y)
        if segs:
            src = _edited(work, src, segs, plan, layout, (src_w, src_h))
        return _render_in(work, src, out_dir, name, start, end, layout, fg_h, ass, face=face, meta=meta,
                          size=(src_w, src_h), overlay=overlay)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _edited(work: Path, src: Path, segs, plan, layout, size) -> Path:
    """The clip's pieces joined into one file, with the replay slowed down and the zooms drawn (see montage.py).
    A zoom would move the webcam picture too, so layouts with a webcam get none. If the zooms cannot be drawn by this
    ffmpeg, the edit is made without them; the cuts and the replay still happen."""
    zooms = montage.map_zooms(segs, plan.get("zooms")) if layout not in montage.WEBCAM_LAYOUTS else []
    out = work / "edit.mp4"
    err = ""
    for zz in ([zooms, []] if zooms else [[]]):
        p = subprocess.run(montage.edit_command(src, out, segs, zz, size), capture_output=True, text=True,
                           encoding="utf-8", errors="replace", creationflags=NO_WINDOW, timeout=RENDER_SECONDS)
        if p.returncode == 0 and out.is_file():
            return out
        err = p.stderr[-800:]
    raise RuntimeError(f"Smart edit failed: {err}")


def _render_in(work: Path, src: Path, out_dir: Path, name: str, start, end, layout, fg_h, ass: str, face=None, meta=None,
               size=(0, 0), overlay=None) -> dict:
    global _qsv_ok
    (work / f"{name}.ass").write_text(ass, encoding="utf-8")
    (work / "f").mkdir()
    for f in config.FONTS_DIR.glob("*.ttf"):
        shutil.copyfile(f, work / "f" / f.name)
    fc = _filter(layout, fg_h, face, *size)
    extra_in = []
    if overlay:      # a picture laid over the frame (the camtop heading): placed by its own size, centred in the bar
        ow, oh = overlay
        fc += f"[v0][1:v]overlay={(W - ow) // 2}:{max(0, (CAM_BAR - oh) // 2)}[vh];"
        extra_in, src_label = ["-i", "hook.png"], "vh"
    else:
        src_label = "v0"
    fc += f"[{src_label}]ass={name}.ass:fontsdir=f[v]"
    base = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.2f}", "-t", f"{end - start:.2f}", "-i", str(src), *extra_in,
            "-filter_complex", fc, "-map", "[v]", "-map", "0:a:0", "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
            "-c:a", "aac", "-b:a", "160k", "-ar", "48000"]
    for k, v in (meta or {}).items():
        if v:
            base += ["-metadata", f"{k}={v}"]
    base += ["-movflags", "+faststart", "-pix_fmt"]
    encoders = []
    if _qsv_ok is not False:
        encoders.append(("qsv", ["nv12", "-c:v", "h264_qsv", "-global_quality", "23", "-preset", "fast"]))
    encoders.append(("x264", ["yuv420p", "-c:v", "libx264", "-crf", "21", "-preset", "veryfast"]))
    err = None
    for label, enc in encoders:
        p = subprocess.run(base + enc + [f"{name}.mp4"], cwd=work, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", creationflags=NO_WINDOW, timeout=RENDER_SECONDS)
        if p.returncode == 0:
            if label == "qsv":
                _qsv_ok = True
            break
        err = p.stderr[-1200:]
        if label == "qsv":
            _qsv_ok = False
    else:
        raise RuntimeError(f"Render failed: {err}")
    cover_t = min(1.2, (end - start) / 2)
    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{cover_t:.2f}", "-i", f"{name}.mp4", "-frames:v", "1",
         "-q:v", "3", f"{name}.jpg"], cwd=work)
    for ext in ("mp4", "jpg", "ass"):
        shutil.move(str(work / f"{name}.{ext}"), str(out_dir / f"{name}.{ext}"))
    return {"file": f"{name}.mp4", "cover": f"{name}.jpg", "layout": layout}

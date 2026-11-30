"""Smart edit: the second pass on a chosen clip, before it is rendered. Ported from gta6-clips (the "montager" agent,
pipeline/montage.py and pipeline/edit.py) and rebuilt on PeakCut's own AI settings and renderer.

The AI that found the clip is shown, for that one clip: the words with their times, the loudness every half second,
the hard cuts in the picture and (when the AI service can look at pictures) a strip of frames labelled with their
time. It answers with an editing plan:

    {"start", "end",                                 exact bounds (seconds of the video, moved at most 8 s)
     "cuts": [[a, b], ...],                          dead air and filler taken out inside the clip
     "zooms": [{"t", "dur", "amount", "fx", "fy"}],  punch-ins on the picture
     "replay": {"from", "to", "speed", "position"} or None,   a slow-motion replay of the payoff
     "emphasis": [...], "notes": "...", "by": "ai" | "auto"}

Every plan goes through `sanitize`, so a strange answer can never make a broken or too short clip. With no AI, or when
it does not answer, `auto_plan` makes a plain one in code: long silent pauses are taken out and there is one punch-in on
the loudest moment. render.py turns a plan into the edited picture (`render.edit_and_render`): the kept pieces are
joined, the replay is slowed down behind a short white flash, the zooms are drawn, and the captions move with the cuts.

The plan is kept on the clip ("edit") with the bounds it was made for. When the person moves the clip's start or end,
the plan is made again for the new bounds. "smart_edit": False on a clip turns all of this off for it."""
import io
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import brain, config, media

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MAX_SHIFT = 8.0             # the plan may move each bound this far from where the first AI put it
MIN_CUT = 0.35              # shorter cuts are not worth a jump
MIN_KEEP = 0.8              # a piece kept between two cuts that is shorter than this flickers: the cuts are joined
ZOOM_RANGE = (0.05, 0.35)
MAX_ZOOMS = 4
REPLAY_LEN = (1.0, 3.0)
REPLAY_SPEED = (0.35, 1.0)
FLASH = 0.12                # the white flash at the start of the replay
CONTEXT = 6.0               # seconds of words and loudness shown either side of the clip
STRIP_FRAMES = 8
DEAD_AIR = 1.4              # auto plan: a pause longer than this with no words and no loud sound is taken out...
KEEP_GAP = 0.35             # ...down to this much breath
AUTO_ZOOM = 0.15
WEBCAM_LAYOUTS = ("gameplay", "camtop", "split")   # a zoom would move the webcam picture too, so these get none


def _num(v, default):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if np.isfinite(f) else default


# ---------------------------------------------------------------- a plan, made safe
def sanitize(plan, start: float, end: float, min_len: float, max_len: float, lo: float = 0.0, hi: float = None,
             words=(), first=None, shift: float = MAX_SHIFT) -> dict:
    """Clamp and clean a plan for a clip. Never raises; whatever does not fit is dropped.

    `start`/`end` are the bounds the first AI chose; the plan's own bounds may move each up to MAX_SHIFT seconds, stay
    inside [lo, hi] (the part of the video that is here) and keep the clip min_len to max_len long. A bound that
    falls inside a word is moved to the edge of that word."""
    plan = dict(plan or {})
    hi = hi if hi is not None else end + MAX_SHIFT
    s = _num(plan.get("start"), start)
    e = _num(plan.get("end"), end)
    s = min(max(s, start - shift, lo), start + shift)
    e = min(max(e, end - shift), end + shift, hi)
    for w in words if shift else ():                 # never cut a word in half (bounds set by hand stay as they are)
        if w["s"] < s < w["e"]:
            s = max(lo, w["s"] - 0.1)
        if w["s"] < e < w["e"]:
            e = min(hi, w["e"] + 0.15)
    if e - s < min_len and shift:
        e = min(hi, s + min_len)
        s = max(lo, e - min_len)
    if e - s > max_len:
        e = s + max_len
    if e - s < min(min_len, end - start) - 0.5:        # nothing sensible left: keep the first AI's bounds
        s, e = start, end
    s, e = round(s, 3), round(e, 3)

    raw = []
    for c in plan.get("cuts") or []:
        if not isinstance(c, (list, tuple)) or len(c) != 2:
            continue
        a, b = _num(c[0], None), _num(c[1], None)
        if a is None or b is None:
            continue
        a, b = sorted((a, b))
        a, b = max(a, s + 0.3), min(b, e - 0.3)       # the opening and the ending are never cut into
        if b - a >= MIN_CUT:
            raw.append([round(a, 3), round(b, 3)])
    raw.sort()
    cuts = []
    for a, b in raw:
        if cuts and a - cuts[-1][1] < MIN_KEEP:
            cuts[-1][1] = max(cuts[-1][1], b)
        else:
            cuts.append([a, b])
    while cuts and (e - s) - sum(b - a for a, b in cuts) < min_len:   # what is kept must stay long enough
        cuts.pop(max(range(len(cuts)), key=lambda i: cuts[i][1] - cuts[i][0]))

    def kept(t):
        return s <= t <= e and not any(a < t < b for a, b in cuts)

    zooms = []
    for z in plan.get("zooms") or []:
        if not isinstance(z, dict) or not kept(_num(z.get("t"), -1)):
            continue
        zooms.append({"t": round(_num(z["t"], s), 3), "dur": round(min(max(_num(z.get("dur"), 1.5), 0.4), 6.0), 3),
                      "amount": round(min(max(_num(z.get("amount"), 0.15), ZOOM_RANGE[0]), ZOOM_RANGE[1]), 3),
                      "fx": round(min(max(_num(z.get("fx"), 0.5), 0.0), 1.0), 3),
                      "fy": round(min(max(_num(z.get("fy"), 0.5), 0.0), 1.0), 3)})
    zooms.sort(key=lambda z: z["t"])
    spaced = []
    for z in zooms:                                   # at most one zoom every 3 seconds
        if not spaced or z["t"] - spaced[-1]["t"] >= 3.0:
            spaced.append(z)
    zooms = spaced[:MAX_ZOOMS]

    replay = plan.get("replay")
    if isinstance(replay, dict) and replay.get("enabled", True) is not False:
        a, b = sorted((_num(replay.get("from"), -1), _num(replay.get("to"), -1)))
        a, b = max(a, s), min(b, e)
        if b - a > REPLAY_LEN[1]:
            a = b - REPLAY_LEN[1]
        speed = min(max(_num(replay.get("speed"), 0.5), REPLAY_SPEED[0]), REPLAY_SPEED[1])
        replay = {"from": round(a, 3), "to": round(b, 3), "speed": round(speed, 3),
                  "position": "end" if replay.get("position") == "end" else "after"}
        total = (e - s) - sum(y - x for x, y in cuts) + (b - a) / speed
        if b - a < REPLAY_LEN[0] or any(x < a < y or x < b < y for x, y in cuts) or total > max_len \
                or (b - a) / speed > 0.35 * total:
            replay = None
    else:
        replay = None
    emphasis = [re.sub(r"[^\w']", "", str(w)).lower() for w in (plan.get("emphasis") or []) if str(w).strip()]
    out = {"start": s, "end": e, "cuts": cuts, "zooms": zooms, "replay": replay,
           "emphasis": [w for w in emphasis if w][:8], "notes": str(plan.get("notes") or "")[:300],
           "by": plan.get("by") if plan.get("by") in ("ai", "auto") else "ai",
           "for": [round(first[0], 2), round(first[1], 2)] if first else [round(start, 2), round(end, 2)]}
    return out


def has_effect(plan) -> bool:
    return bool(plan and (plan.get("cuts") or plan.get("zooms") or plan.get("replay")))


# ---------------------------------------------------------------- the timeline a plan makes
@dataclass
class Segment:
    a: float                 # seconds of the source
    b: float
    speed: float = 1.0
    replay: bool = False

    @property
    def out_len(self) -> float:
        return (self.b - self.a) / self.speed


def timeline(plan, start: float, end: float) -> list:
    """The kept pieces of [start, end] in order, with the replay put in after its payoff or at the end."""
    plan = plan or {}
    pieces, t = [], start
    for a, b in plan.get("cuts") or []:
        if a > t:
            pieces.append(Segment(t, a))
        t = max(t, b)
    if t < end:
        pieces.append(Segment(t, end))
    rp = plan.get("replay")
    if not rp:
        return pieces
    rseg = Segment(rp["from"], rp["to"], rp["speed"], replay=True)
    if rp.get("position") == "end":
        return pieces + [rseg]
    out = []
    for p in pieces:
        if rseg is not None and p.a < rp["to"] < p.b:          # split the piece at the payoff, replay, then go on
            out += [Segment(p.a, rp["to"]), rseg, Segment(rp["to"], p.b)]
            rseg = None
        else:
            out.append(p)
            if rseg is not None and abs(p.b - rp["to"]) < 1e-3:
                out.append(rseg)
                rseg = None
    if rseg is not None:
        out.append(rseg)
    return out


def total_len(segs) -> float:
    return sum(s.out_len for s in segs)


def map_time(segs, t: float):
    """A second of the source -> the same moment in the edited clip (its first, normal-speed showing); None if cut."""
    off = 0.0
    for s in segs:
        if not s.replay and s.a <= t <= s.b:
            return off + (t - s.a) / s.speed
        off += s.out_len
    return None


def map_words(segs, words) -> list:
    """Caption words ({"w", "s", "e"} in source seconds) moved onto the edited clip. Words in a cut part drop out, and
    the replay plays without captions."""
    out = []
    for w in words:
        a, b = map_time(segs, float(w["s"])), map_time(segs, float(w["e"]))
        if a is None and b is None:
            continue
        a = b - 0.05 if a is None else a
        b = a + 0.05 if b is None or b <= a else b
        out.append(dict(w, s=round(a, 3), e=round(b, 3)))
    return out


def map_zooms(segs, zooms) -> list:
    out = []
    for z in zooms or []:
        t = map_time(segs, z["t"])
        if t is not None:
            out.append(dict(z, t=round(t, 3)))
    off = 0.0
    for s in segs:                 # the replay always gets a gentle push-in on the centre
        if s.replay:
            out.append({"t": round(off, 3), "dur": round(s.out_len, 3), "amount": 0.18, "fx": 0.5, "fy": 0.5})
        off += s.out_len
    return out


def zoom_scale(zooms, ramp: float = 0.18) -> tuple:
    """ffmpeg expressions for the zooms: (scale factor, horizontal focus, vertical focus), in the edited clip's time t.
    Each zoom eases in and out over `ramp` seconds, so it reads as a punch, not a jump."""
    z, fx, fy = "1", "0.5", "0.5"
    for p in zooms:
        t0, t1 = p["t"], p["t"] + p["dur"]
        w = f"(clip((t-{t0:.3f})/{ramp},0,1)*(1-clip((t-{t1:.3f})/{ramp},0,1)))"
        z += f"+{p['amount']:.3f}*{w}"
        fx += f"+({p['fx'] - 0.5:.3f})*{w}"
        fy += f"+({p['fy'] - 0.5:.3f})*{w}"
    return z, f"clip({fx},0,1)", f"clip({fy},0,1)"


def _atempo(speed: float) -> str:
    parts, s = [], speed
    while s < 0.5:                 # atempo takes 0.5 to 2 at a time
        parts.append("atempo=0.5")
        s /= 0.5
    parts.append(f"atempo={s:.4f}")
    return ",".join(parts)


def edit_command(src, out, segs, zooms, size, has_audio=True, fps=30) -> list:
    """One ffmpeg run: every piece is trimmed from the source, sped up or down, joined, and the zooms drawn. The
    source is opened at the first piece (a fast seek), so the trim times are counted from there."""
    first, last = min(s.a for s in segs), max(s.b for s in segs)
    n = len(segs)
    parts = [f"[0:v]split={n}" + "".join(f"[vi{i}]" for i in range(n))] if n > 1 else []
    if has_audio and n > 1:
        parts.append(f"[0:a]asplit={n}" + "".join(f"[ai{i}]" for i in range(n)))
    labels = []
    for i, s in enumerate(segs):
        a, b = s.a - first, s.b - first
        v = f"{'[vi%d]' % i if n > 1 else '[0:v]'}trim={a:.3f}:{b:.3f},setpts=(PTS-STARTPTS)/{s.speed:.4f},fps={fps},format=yuv420p"
        if s.replay:
            v += f",fade=t=in:st=0:d={FLASH:.3f}:color=white"
        parts.append(v + f"[v{i}]")
        if has_audio:
            au = f"{'[ai%d]' % i if n > 1 else '[0:a]'}atrim={a:.3f}:{b:.3f},asetpts=PTS-STARTPTS"
            if abs(s.speed - 1.0) > 1e-3:
                au += "," + _atempo(s.speed)
            parts.append(au + f",aresample=48000[a{i}]")
            labels.append(f"[v{i}][a{i}]")
        else:
            labels.append(f"[v{i}]")
    joined = "[vj]" if zooms else "[v]"
    parts.append("".join(labels) + f"concat=n={n}:v=1:a={1 if has_audio else 0}" + (joined + "[a]" if has_audio else joined))
    if zooms:
        w, h = (int(size[0]) // 2) * 2, (int(size[1]) // 2) * 2
        z, fx, fy = zoom_scale(zooms)
        parts.append(f"[vj]scale=w='trunc({w}*({z})/2)*2':h='trunc({h}*({z})/2)*2':eval=frame,"
                     f"crop={w}:{h}:x='(iw-{w})*({fx})':y='(ih-{h})*({fy})',setsar=1[v]")
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{first:.3f}", "-t", f"{last - first + 0.5:.3f}", "-i", str(src),
           "-filter_complex", ";".join(parts), "-map", "[v]"]
    if has_audio:
        cmd += ["-map", "[a]", "-c:a", "aac", "-b:a", "256k", "-ar", "48000"]
    return cmd + ["-c:v", "libx264", "-preset", "veryfast", "-crf", "15", "-pix_fmt", "yuv420p", str(out)]


# ---------------------------------------------------------------- what the AI is shown
def _audio(src: Path, a: float, b: float) -> np.ndarray:
    """Mono 16 kHz float audio of [a, b] seconds of a file."""
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, a):.3f}", "-t", f"{max(0.1, b - a):.3f}", "-i", str(src),
                        "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True, timeout=120,
                       creationflags=NO_WINDOW)
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def loudness(src: Path, a: float, b: float, step: float = 0.5) -> list:
    """dB above or below the window's usual level, every `step` seconds (a scream or a hit stands out as +10 to +20)."""
    x = _audio(src, a, b)
    hop = int(16000 * step)
    if len(x) < hop:
        return []
    n = len(x) // hop
    db = 20 * np.log10(np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-10))
    db = np.maximum(db, brain.SILENCE_DB)
    return [round(float(v), 1) for v in db - np.median(db)]


def hard_cuts(src: Path, a: float, b: float, threshold: float = 0.4) -> list:
    """Seconds of the file where the picture jumps to something else (a scene change), inside [a, b]."""
    p = subprocess.run(["ffmpeg", "-v", "info", "-ss", f"{max(0.0, a):.3f}", "-t", f"{max(0.1, b - a):.3f}", "-i", str(src),
                        "-an", "-vf", f"scale=320:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
                       creationflags=NO_WINDOW)
    return [round(max(0.0, a) + float(m), 2) for m in re.findall(r"pts_time:([\d.]+)", p.stderr)][:20]


def strip(src: Path, a: float, b: float, n: int = STRIP_FRAMES, label_off: float = 0.0) -> bytes:
    """`n` frames spread over [a, b], 256 px wide, side by side, each labelled with its second (in the video's time,
    which is the file's time plus `label_off`). One small JPEG the AI can read."""
    from PIL import Image, ImageDraw
    tiles = []
    for k in range(n):
        t = a + (b - a) * (k + 0.5) / n
        p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(src), "-frames:v", "1",
                            "-vf", "scale=256:-2", "-f", "image2pipe", "-c:v", "mjpeg", "-"],
                           capture_output=True, timeout=60, creationflags=NO_WINDOW)
        if not p.stdout:
            continue
        im = Image.open(io.BytesIO(p.stdout)).convert("RGB")
        d = ImageDraw.Draw(im)
        label = f"{t + label_off:.1f}s"
        d.rectangle([0, 0, 8 + 9 * len(label), 18], fill=(0, 0, 0))
        d.text((4, 3), label, fill=(255, 255, 0))
        tiles.append(im)
    if not tiles:
        return b""
    h = max(t.height for t in tiles)
    sheet = Image.new("RGB", (sum(t.width for t in tiles), h))
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width
    out = io.BytesIO()
    sheet.save(out, "JPEG", quality=80)
    return out.getvalue()


# ---------------------------------------------------------------- making the plan
def auto_plan(words, start: float, end: float, loud: list, lo_t: float, min_len: float) -> dict:
    """Code only: long silent pauses come out, and there is one punch-in on the loudest moment."""
    step = 0.5
    curve = np.array(loud or [0.0])

    def level(a, b):
        i0, i1 = int((a - lo_t) / step), int((b - lo_t) / step) + 1
        seg = curve[max(0, i0): max(i0 + 1, i1)]
        return float(seg.max()) if len(seg) else 0.0

    spoken = sorted((float(w["s"]), float(w["e"])) for w in words if start <= w["s"] <= end)
    gaps, t = [], start
    for a, b in spoken:
        if a - t >= DEAD_AIR:
            gaps.append((t, a))
        t = max(t, b)
    cuts = [[round(a + KEEP_GAP / 2, 3), round(b - KEEP_GAP / 2, 3)] for a, b in gaps
            if a > start + 0.5 and b < end - 0.5 and level(a, b) < 3]          # really quiet, not a wordless scream
    zooms = []
    if len(curve) > 2:
        i0, i1 = max(0, int((start - lo_t) / step)), int((end - lo_t) / step)
        inside = curve[i0:i1] if i1 > i0 else curve
        if len(inside) and float(inside.max()) >= 6:                           # only when something really stands out
            peak = lo_t + (i0 + int(np.argmax(inside)) + 0.5) * step
            zooms = [{"t": round(max(peak - 0.3, start), 3), "dur": 1.6, "amount": AUTO_ZOOM, "fx": 0.5, "fy": 0.5}]
    return {"start": start, "end": end, "cuts": cuts, "zooms": zooms, "replay": None, "emphasis": [],
            "notes": "Made without the AI: long pauses taken out" + (", one punch-in on the loudest moment." if zooms else "."),
            "by": "auto"}


def shifted(plan, d: float):
    """The same plan with every time moved by `d` seconds (from the video's time to a piece of it, and back)."""
    if not plan:
        return plan
    out = dict(plan, start=round(plan["start"] + d, 3), end=round(plan["end"] + d, 3),
               cuts=[[round(a + d, 3), round(b + d, 3)] for a, b in plan.get("cuts") or []],
               zooms=[dict(z, t=round(z["t"] + d, 3)) for z in plan.get("zooms") or []])
    if plan.get("replay"):
        out["replay"] = dict(plan["replay"], **{"from": round(plan["replay"]["from"] + d, 3), "to": round(plan["replay"]["to"] + d, 3)})
    return out


def plan(clip: dict, words: list, src: Path, off: float, min_len: float, max_len: float, lo: float, hi: float,
         lock: bool = False, log=print) -> dict:
    """The editing plan for one clip, in the video's own seconds. Asks the AI when it is set up; otherwise, or when it
    does not answer, makes the plain plan in code. Never raises: a clip is never lost to its edit."""
    start, end = float(clip["start"]), float(clip["end"])
    a, b = max(lo, start - CONTEXT), min(hi, end + CONTEXT)
    near = [w for w in words if a <= w["s"] <= b]
    try:
        loud = loudness(src, a - off, b - off)
    except Exception:  # noqa: BLE001 - no sound read: the plan is made from the words
        loud = []
    raw = None
    if config.ai_ready():
        try:
            cuts_at = [t + off for t in hard_cuts(src, a - off, b - off)]
        except Exception:  # noqa: BLE001
            cuts_at = []
        try:
            pic = strip(src, start - off, end - off, label_off=off)
        except Exception:  # noqa: BLE001 - no frames: words and loudness only
            pic = b""
        try:
            raw = brain.plan_edit(clip.get("scene") or clip.get("reason") or "", clip.get("hook") or "", start, end,
                                  near, loud, a, cuts_at, min_len, max_len, strip=pic or None)
            raw["by"] = "ai"
        except Exception as e:  # noqa: BLE001
            log(f"Smart edit: the AI did not answer ({str(e)[:120]}), a plain edit is used.")
            raw = None
    if raw is None:
        raw = auto_plan(near, start, end, loud, a, min_len)
    return sanitize(raw, start, end, min_len, max_len, lo, hi, near, first=(start, end), shift=0.0 if lock else MAX_SHIFT)

"""Find videos worth clipping, with no API keys: fresh Twitch and Kick clips of chosen channels, and YouTube videos on
a topic. Everything found is ranked by how popular it is right now, the AI looks at the best ones before anything is
downloaded, and the person picks what to clip (or clips the top few in one press).

Where it looks (all through yt-dlp, the same tool that downloads the videos):
- Twitch: each channel's most viewed clips of the last day and week (twitch.tv/<channel>/clips). When a game is set,
  only clips from that game are kept (each clip's own page says which game it was).
- YouTube: a search for each topic phrase, sorted by views, limited to today or this week.
- Kick: each channel's newest clips (kick.com/<channel>/clips); the game is in the listing itself.

How it ranks (`score`): views per hour since posting and total views, likes and comments per view, words in the
title that usually mean a good moment (bug, fail, insane...) up, re-uploads and compilations by other channels down,
risky titles (money glitch, leaks) and very long videos far down, a streamer's own Twitch or Kick clip up (it is
short, and it is the moment itself). Then the AI's opinion weighs most (`brain.pick_videos`): it reads the title,
description, numbers, top comments and thumbnail, and says how likely there is a short clip worth posting inside.

Each person has their own settings and their own list, kept in their data folder (hunt/settings.json and
hunt/found.json). Ported from gta6-clips (pipeline/hunt.py and pipeline/picker.py), rebuilt on PeakCut's own AI
settings, so any AI service works for the picker, not only Gemini."""
import json
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config, ctx, media

# ---------------------------------------------------------------- settings
# Filled in for GTA 6 because that is what this copy is used for; every list can be changed on the Find videos page.
DEFAULTS = {
    "topic": "GTA 6",
    "game": "Grand Theft Auto VI",           # Twitch and Kick clips must be from this game; empty: any game
    "youtube_queries": ["xQc GTA 6", "Kai Cenat GTA 6", "IShowSpeed GTA 6", "TheBurntPeanut GTA 6", "Jynxzi GTA 6",
                        "CaseOh GTA 6", "Lacy GTA 6", "streamer reacts GTA 6", "GTA 6 stream funny moment",
                        "GTA 6 streamer rage", "GTA 6 easter egg", "GTA 6 physics glitch"],
    "must_match": ["gta 6", "gta vi", "gta6"],  # a YouTube video must say one of these in its title or tags
    "twitch_channels": ["kaicenat", "xqc", "jynxzi", "caseoh_", "lacy", "hasanabi", "theburntpeanut", "stableronaldo",
                        "jasontheween", "summit1g", "ohnepixel", "zackrawrr", "moonmoon", "lirik", "tarik",
                        "extraemily", "plaqueboymax", "fanum", "sketch"],
    "kick_channels": ["xqc", "hstikkytokky", "adinross", "n3on", "iceposeidon", "cuffem"],
    "sources": ["twitch", "youtube", "kick"],
    "hours": 48,                    # how fresh: Twitch and Kick clips from the last N hours (YouTube: at least 24)
    "per_channel": 5,               # the best fresh clips looked at closely per channel
    "per_query": 10,                # YouTube results read per search phrase
    "youtube_max_minutes": 15,      # longer YouTube videos are left out: few moments, slow to process
    "min_views": {"youtube": 20000, "twitch": 1000, "kick": 200},
    "english_only": True,
    "picker": True,                 # the AI looks at the best finds before anything is downloaded
    "picker_top": 25,               # how many of the best by popularity it looks at
    "picker_min": 30,               # below this the AI's answer hides the video
    "title_bonus": ["bug", "glitch", "wtf", "funny", "insane", "physics", "easter egg", "lol", "ragdoll", "fail",
                    "i found", "secret", "hidden", "you missed", "nobody noticed", "npc", "crazy", "broke"],
    "title_penalty": ["money glitch", "unlimited money", "infinite money", "mod menu", "leak", "full game",
                      "walkthrough", "live!", "🔴", "spoiler", "ending"],
    "reedit_words": ["compilation", "funny moments", "best moments", "best of", "montage", "top 10", "top 5",
                     "top 20", "highlights", "moments #", "fails #", "episode", "reacts to", "reaction to"],
    "nsfw_words": ["nude", "naked", "nsfw", "sex scene", "topless", "porn", "18+"],
    "twitch_bonus": 3.0,            # a streamer's own clip: short, the moment itself, nobody else's edit
    "reedit_penalty": 1.5,
}
SOURCES = {"twitch": "Twitch clips", "youtube": "YouTube search", "kick": "Kick clips"}
LISTS = ("youtube_queries", "must_match", "twitch_channels", "kick_channels", "title_bonus", "title_penalty",
         "reedit_words", "nsfw_words")
NUMBERS = {"hours": (1, 24 * 14), "per_channel": (1, 20), "per_query": (1, 30), "youtube_max_minutes": (1, 240),
           "picker_top": (0, 60), "picker_min": (0, 100), "twitch_bonus": (0, 10), "reedit_penalty": (0, 10)}
KEEP_FOUND = 400                    # the list keeps at most this many finds, the newest
_CHANNEL = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{1,40}$")


def _dir(uid=None) -> Path:
    d = config.user_dir(uid or ctx.uid()) / "hunt"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read(f: Path, default):
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(f: Path, data):
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(f)


def settings(uid=None) -> dict:
    saved = _read(_dir(uid) / "settings.json", {})
    out = {**DEFAULTS, **{k: v for k, v in saved.items() if k in DEFAULTS}}
    out["min_views"] = {**DEFAULTS["min_views"], **(saved.get("min_views") or {})}
    return out


def _channel(v: str) -> str:
    """A channel typed as a name, @name or a full link: just the name."""
    v = str(v or "").strip().lstrip("@")
    m = re.search(r"(?:twitch\.tv|kick\.com)/([A-Za-z0-9_][A-Za-z0-9_.-]*)", v)
    if m:
        v = m.group(1)
    return v.lower() if _CHANNEL.match(v) else ""


def clean_settings(body: dict) -> dict:
    """Only known settings, each inside its range. Lists may be sent as a list or as text, one item per line."""
    cur = settings()
    for k in LISTS:
        if k in body:
            v = body[k]
            items = v.splitlines() if isinstance(v, str) else (v if isinstance(v, list) else [])
            if isinstance(v, str) and len(items) <= 1 and "," in v:
                items = v.split(",")
            items = [str(x).strip()[:80] for x in items if str(x).strip()][:60]
            if k.endswith("_channels"):
                items = [c for c in (_channel(x) for x in items) if c]
            cur[k] = list(dict.fromkeys(items))
    for k, (lo, hi) in NUMBERS.items():
        if k in body and body[k] not in ("", None):
            try:
                n = float(body[k])
            except (TypeError, ValueError):
                raise ValueError(f"{k.replace('_', ' ').capitalize()} must be a number.")
            if not math.isfinite(n):
                raise ValueError(f"{k.replace('_', ' ').capitalize()} must be a number.")
            cur[k] = max(lo, min(hi, n if isinstance(DEFAULTS[k], float) else int(n)))
    for k in ("topic", "game"):
        if k in body:
            cur[k] = re.sub(r"[\x00-\x1f<>]", "", str(body[k] or "")).strip()[:60]
    for k in ("english_only", "picker"):
        if k in body:
            cur[k] = bool(body[k])
    if "sources" in body:
        got = body["sources"] if isinstance(body["sources"], list) else str(body["sources"]).split(",")
        cur["sources"] = [s for s in dict.fromkeys(str(x).strip().lower() for x in got) if s in SOURCES]
    if isinstance(body.get("min_views"), dict):
        for site in ("youtube", "twitch", "kick"):
            if site in body["min_views"]:
                try:
                    cur["min_views"][site] = max(0, min(10_000_000, int(float(body["min_views"][site]))))
                except (TypeError, ValueError):
                    raise ValueError("Minimum views must be a number.")
    return cur


def save_settings(body: dict) -> dict:
    s = clean_settings(body or {})
    _write(_dir() / "settings.json", s)
    return s


# ---------------------------------------------------------------- reading the sites (yt-dlp, no keys)
def _ydl(extra):
    import yt_dlp
    return yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "logger": media._Quiet(), "skip_download": True,
                             "socket_timeout": 20, **media.cookie_opts(), **extra})


def flat_list(url: str, limit: int) -> list:
    """A cheap listing of a page of videos: id, address, title, and the time and views when the site gives them."""
    try:
        with _ydl({"extract_flat": "in_playlist", "playlistend": int(limit)}) as y:
            got = y.extract_info(url, download=False) or {}
    except Exception as e:  # noqa: BLE001 - one channel or search failing never stops the others
        if media.note_refusal(url, e):
            raise media.YouTubeBlocked(media.YT_BLOCKED) from None
        return []
    return [e for e in (got.get("entries") or []) if isinstance(e, dict)]


def metadata(url: str, comments: int = 0) -> dict | None:
    """Everything a video's own page says about it. With `comments`, also its top comments (YouTube)."""
    extra = {"noplaylist": True}
    if comments:
        extra.update(getcomments=True, extractor_args={"youtube": {"max_comments": [str(comments), str(comments), "0", "0"],
                                                                      "comment_sort": ["top"]}})
    try:
        with _ydl(extra) as y:
            return y.extract_info(url, download=False)
    except Exception as e:  # noqa: BLE001
        media.note_refusal(url, e)
        return None


LATIN = re.compile(r"[A-Za-z]")
NON_LATIN = re.compile(r"[Ѐ-ӿ؀-ۿऀ-ॿ぀-ヿ一-鿿가-힯]")
OTHER_LANG = re.compile(r"\b(jugando|primera vez|ao vivo|jogando|przetrwa|godzin|dia \d|parte \d|episodio|mejores|momentos)\b", re.I)


def english_title(title) -> bool:
    """A rough check for an English title: Latin letters, no Cyrillic, Arabic, Hindi or CJK, no common es/pt/pl words."""
    t = str(title or "")
    return not NON_LATIN.search(t) and len(LATIN.findall(t)) >= 4 and not OTHER_LANG.search(t)


def _ts(e) -> float:
    try:
        return float(e.get("timestamp") or e.get("release_timestamp") or 0)
    except (TypeError, ValueError):
        return 0.0


def _thumb(e) -> str:
    t = e.get("thumbnail") or ""
    if not t and isinstance(e.get("thumbnails"), list) and e["thumbnails"]:
        t = (e["thumbnails"][-1] or {}).get("url") or ""
    return t if str(t).startswith("https://") else ""


def _per_hour(e, now) -> float:
    return (e.get("view_count") or 0) / max((now - _ts(e)) / 3600, 0.5)


def twitch_items(s: dict, hours: float) -> list:
    """The most viewed fresh clips of each Twitch channel, from the set game when there is one."""
    now, game = time.time(), (s.get("game") or "").lower()
    ranges = ["24hr"] if hours <= 24 else ["24hr", "7d"]
    floor = int(s["min_views"].get("twitch", 0))

    def listing(ch):
        seen, entries = set(), []
        for rng in ranges:
            for e in flat_list(f"https://www.twitch.tv/{ch}/clips?filter=clips&range={rng}", 60):
                if e.get("id") not in seen:
                    seen.add(e.get("id"))
                    entries.append(e)
        fresh = [e for e in entries if _ts(e) and now - _ts(e) <= hours * 3600 and (e.get("view_count") or 0) >= floor]
        fresh.sort(key=lambda e: _per_hour(e, now), reverse=True)
        return [dict(e, _channel=ch) for e in fresh[:int(s["per_channel"])]]

    chans = s.get("twitch_channels") or []
    with ThreadPoolExecutor(8) as pool:
        picked = [e for part in pool.map(listing, chans) for e in part]
        # only a clip's own page says which game it is from; asked only when a game is set
        metas = list(pool.map(lambda e: metadata(e.get("url") or e.get("webpage_url")) if game else e, picked))
    out = []
    for e, m in zip(picked, metas):
        if not m:
            continue
        if game and game not in [str(c).lower() for c in (m.get("categories") or [])]:
            continue
        out.append({"platform": "twitch", "kind": "clip", "url": m.get("webpage_url") or e.get("url"),
                    "title": m.get("title") or e.get("title") or "", "channel": m.get("channel") or e["_channel"],
                    "views": m.get("view_count") or e.get("view_count") or 0, "duration": m.get("duration") or e.get("duration") or 0,
                    "published": _ts(m) or _ts(e), "thumbnail": _thumb(m) or _thumb(e), "found_by": "twitch:" + e["_channel"]})
    return out


def youtube_items(s: dict, hours: float) -> list:
    """YouTube search for each topic phrase, most viewed first, limited to today or this week."""
    hours = max(hours, 24.0)                  # a popular YouTube video needs a day to gather views
    sp = "CAMSAggC" if hours <= 24 else "CAMSAggD"      # sort by views, uploaded today / this week
    floor = int(s["min_views"].get("youtube", 0))
    max_s = float(s["youtube_max_minutes"]) * 60
    if media.youtube_paused():
        raise media.YouTubeBlocked(media.YT_BLOCKED)

    def listing(q):
        url = "https://www.youtube.com/results?search_query=" + re.sub(r"\s+", "+", q.strip()) + "&sp=" + sp
        return [dict(e, _q=q) for e in flat_list(url, int(s["per_query"]))]

    with ThreadPoolExecutor(6) as pool:
        entries = [e for part in pool.map(listing, s.get("youtube_queries") or []) for e in part]
        seen, keep = set(), []
        for e in entries:
            if not e.get("id") or e["id"] in seen:
                continue
            seen.add(e["id"])
            if not e.get("duration") or e["duration"] > max_s:      # live streams have no length
                continue
            if (e.get("view_count") or 0) < floor:
                continue
            if s.get("english_only") and not english_title(e.get("title")):
                continue
            keep.append(e)
        metas = list(pool.map(lambda e: metadata(e.get("url") or f"https://www.youtube.com/watch?v={e['id']}"), keep))
    now, must = time.time(), [m.lower() for m in s.get("must_match") or []]
    out = []
    for e, m in zip(keep, metas):
        if not m or not _ts(m) or now - _ts(m) > hours * 3600:
            continue
        if m.get("is_live") or m.get("live_status") in ("is_live", "is_upcoming", "post_live") or not m.get("duration"):
            continue
        lang = str(m.get("language") or "").lower()
        if s.get("english_only") and lang and not lang.startswith("en"):
            continue
        hay = ((m.get("title") or "") + " " + " ".join(m.get("tags") or [])).lower()
        if must and not any(w in hay for w in must):
            continue
        out.append({"platform": "youtube", "kind": "video", "url": m.get("webpage_url") or e.get("url"),
                    "title": m.get("title") or "", "channel": m.get("channel") or m.get("uploader") or "",
                    "views": m.get("view_count") or 0, "likes": m.get("like_count"), "comments": m.get("comment_count"),
                    "duration": m.get("duration") or 0, "published": _ts(m), "thumbnail": _thumb(m),
                    "description": (m.get("description") or "")[:500], "found_by": "youtube:" + e["_q"]})
    return out


def kick_items(s: dict, hours: float) -> list:
    """Each Kick channel's fresh clips. The listing already says the game, the time and the views."""
    now, game = time.time(), (s.get("game") or "").lower()
    floor = int(s["min_views"].get("kick", 0))

    def listing(ch):
        fresh = []
        for e in flat_list(f"https://kick.com/{ch}/clips?sort=date&range=day", 40):
            cats = [str(c).lower() for c in (e.get("categories") or [])]
            if game and cats and not any(game in c for c in cats):
                continue
            if not _ts(e) or now - _ts(e) > hours * 3600 or (e.get("view_count") or 0) < floor:
                continue
            fresh.append(e)
        fresh.sort(key=lambda e: _per_hour(e, now), reverse=True)
        return [dict(e, _channel=ch) for e in fresh[:int(s["per_channel"])]]

    with ThreadPoolExecutor(8) as pool:
        picked = [e for part in pool.map(listing, s.get("kick_channels") or []) for e in part]
    return [{"platform": "kick", "kind": "clip" if "/clips/" in str(e.get("url") or "") else "video",
             "url": e.get("url") or e.get("webpage_url"), "title": e.get("title") or "",
             "channel": e.get("channel") or e.get("uploader") or e["_channel"], "views": e.get("view_count") or 0,
             "duration": e.get("duration") or 0, "published": _ts(e), "thumbnail": _thumb(e),
             "found_by": "kick:" + e["_channel"]} for e in picked if e.get("url") or e.get("webpage_url")]


COLLECTORS = {"twitch": twitch_items, "youtube": youtube_items, "kick": kick_items}


# ---------------------------------------------------------------- ranking
def _has(title: str, words) -> bool:
    return any(str(w).lower() in title for w in words or [] if str(w).strip())


def nsfw(item: dict, s: dict) -> bool:
    return _has(str(item.get("title") or "").lower(), s.get("nsfw_words"))


def score(item: dict, s: dict, now: float = None) -> float:
    """Popularity first, then what the title says, then the AI's opinion (it weighs most when there is one)."""
    now = now or time.time()
    age_h = max((now - item["published"]) / 3600, 0.5) if item.get("published") else 24.0
    views = item.get("views") or 0
    out = math.log10(1 + views / age_h) + 0.5 * math.log10(1 + views)
    likes, comments = item.get("likes"), item.get("comments")
    if views >= 1000 and likes is not None:
        out += max(-0.8, min(1.5, (likes / views - 0.025) * 40))       # about 2-3% is normal, 5% and more is loved
    if views >= 1000 and comments:
        out += max(0.0, min(0.8, (comments / views - 0.001) * 300))    # people talk about it
    title = str(item.get("title") or "").lower()
    if _has(title, s.get("title_bonus")):
        out += 0.7
    if _has(title, s.get("title_penalty")):
        out -= 3.0
    if _has(title, s.get("reedit_words")):
        out -= float(s.get("reedit_penalty", 1.5))
    if item.get("kind") == "clip":
        out += float(s.get("twitch_bonus", 3.0))
    if views < int(s["min_views"].get(item.get("platform"), 0)):
        out -= 5.0
    if (item.get("duration") or 0) > float(s.get("youtube_max_minutes", 15)) * 60:
        out -= 5.0
    pick = (item.get("pick") or {}).get("score")
    if pick is not None:
        out += (float(pick) - 50) / 12
    return round(out, 3)


def ranked(items: list, s: dict) -> list:
    """Finds still to decide on, best first. The AI's "no" hides a video; so do clipped and hidden ones."""
    now = time.time()
    live = [i for i in items if not i.get("hidden") and not i.get("job")
            and not ((i.get("pick") or {}).get("score", 100) < int(s.get("picker_min", 30)))]
    for i in live:
        i["score"] = score(i, s, now)
    return sorted(live, key=lambda i: -i["score"])


# ---------------------------------------------------------------- one search, in the background
_state: dict = {}            # user -> {"running", "stage", "started", "finished", "error", "counts"}
_locks: dict = {}


def _lock(uid):
    return _locks.setdefault(uid, threading.Lock())


def found(uid=None) -> list:
    return _read(_dir(uid) / "found.json", [])


def _save_found(items, uid=None):
    items = sorted(items, key=lambda i: -(i.get("seen") or 0))[:KEEP_FOUND]
    _write(_dir(uid) / "found.json", items)


def _iid(url: str) -> str:
    import hashlib
    return hashlib.sha1(media.canonical_url(url).encode()).hexdigest()[:12]


def state(uid=None) -> dict:
    return dict(_state.get(uid or ctx.uid()) or {"running": False})


def _set(uid, **kw):
    _state.setdefault(uid, {"running": False}).update(kw)
    ctx.bump(uid)


def start(sources=None) -> dict:
    """Start a search for the person asking. Only one at a time per person."""
    uid = ctx.uid()
    s = settings()
    if sources is not None:
        s["sources"] = [x for x in sources if x in SOURCES]
    if not s["sources"]:
        raise ValueError("Tick at least one place to search.")
    if state(uid).get("running"):
        raise RuntimeError("A search is already running. Wait for it to finish.")
    _set(uid, running=True, stage="Starting", started=time.time(), finished=None, error=None, counts={})
    threading.Thread(target=ctx.bind(lambda: _run(uid, s)), daemon=True, name="hunt").start()
    return state(uid)


def _run(uid, s):
    with _lock(uid):
        try:
            _search(uid, s)
            _set(uid, running=False, stage="Done", finished=time.time())
        except Exception as e:  # noqa: BLE001
            _set(uid, running=False, stage="Stopped", finished=time.time(), error=str(e)[:300])


def _search(uid, s):
    from . import usage
    old = {i["id"]: i for i in found(uid)}
    counts, notes = {}, []
    now = time.time()
    for name in s["sources"]:
        _set(uid, stage=f"Looking at {SOURCES[name]}")
        before = len(notes)
        try:
            got = COLLECTORS[name](s, float(s["hours"]))
        except media.YouTubeBlocked as e:
            got = []
            notes.append(str(e))
        except Exception as e:  # noqa: BLE001 - one site failing never stops the others
            got = []
            notes.append(f"{SOURCES[name]}: {str(e)[:120]}")
        fresh = 0
        for it in got:
            if not it.get("url") or nsfw(it, s) or not media.site_allowed(it["url"]):
                continue
            iid = _iid(it["url"])
            prev = old.get(iid)
            if prev:          # seen before: new numbers, but what the person and the AI decided stays
                prev.update({k: v for k, v in it.items() if v not in (None, "")}, seen=now)
            else:
                old[iid] = dict(it, id=iid, seen=now, first_seen=now)
                fresh += 1
        if not got and len(notes) == before:      # nothing, and no reason given yet: say what to check
            notes.append(f"{SOURCES[name]}: nothing fresh found. Check the names in Search settings, widen the hours, "
                         "or the site may be refusing for a while.")
        counts[name] = {"found": len(got), "new": fresh}
        _set(uid, counts=counts)
    items = list(old.values())
    _mark_clipped(items)
    if s.get("picker") and int(s.get("picker_top", 0)) > 0 and config.ai_ready():
        _set(uid, stage="The AI is looking at the best finds")
        usage.set_context(None, "Finding videos")
        todo = [i for i in ranked(items, s) if "pick" not in i][:int(s["picker_top"])]
        if todo:
            try:
                pick(todo, s, uid)
            except Exception as e:  # noqa: BLE001 - the list stays in popularity order
                notes.append(f"The AI could not look at the finds: {str(e)[:120]}")
    _save_found(items, uid)
    _set(uid, notes=notes)


def _mark_clipped(items):
    """A find this person already added as a video is shown as clipped, wherever it was added from."""
    from . import jobs
    have = {}
    for j in jobs.list_jobs():
        src = j.get("source") or {}
        if src.get("type") == "url":
            have[src.get("canonical") or media.canonical_url(src.get("url", ""))] = j["id"]
    for i in items:
        jid = have.get(media.canonical_url(i["url"]))
        if jid and not i.get("job"):
            i["job"] = jid


# ---------------------------------------------------------------- the AI looks before anything is downloaded
def thumb_path(iid: str, uid=None) -> Path:
    return _dir(uid) / "thumbs" / f"{iid}.jpg"


def _fetch_thumb(item: dict, uid) -> bytes:
    """The video's thumbnail, saved for the page (it may only show pictures from this site) and for the AI."""
    f = thumb_path(item["id"], uid)
    if f.is_file():
        return f.read_bytes()
    url = str(item.get("thumbnail") or "")
    if not url.startswith("https://"):
        return b""
    import httpx
    try:
        r = httpx.get(url.replace("maxresdefault", "hqdefault").replace(".webp", ".jpg"), timeout=15, follow_redirects=True,
                      headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200 or len(r.content) > 2_000_000 or not r.headers.get("content-type", "").startswith("image/"):
            return b""
        data = r.content
        if not data.startswith(b"\xff\xd8"):       # webp or png: made into a small jpeg the AI and the page both read
            from io import BytesIO
            from PIL import Image
            im = Image.open(BytesIO(data)).convert("RGB")
            im.thumbnail((480, 480))
            out = BytesIO()
            im.save(out, "JPEG", quality=80)
            data = out.getvalue()
    except Exception:  # noqa: BLE001 - no picture is fine
        return b""
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(data)
    return data


def top_comments(url: str, n: int = 10) -> list:
    m = metadata(url, comments=n) or {}
    rows = sorted(m.get("comments") or [], key=lambda c: -(c.get("like_count") or 0))
    return [f"[{c.get('like_count') or 0} likes] {str(c.get('text') or '')[:200]}" for c in rows[:n]]


def pick(items: list, s: dict, uid=None) -> int:
    """Ask the AI about these finds; its answer is kept on each one. Returns how many it answered for."""
    from . import brain
    uid = uid or ctx.uid()
    with ThreadPoolExecutor(6) as pool:
        thumbs = list(pool.map(lambda i: _fetch_thumb(i, uid), items))
        comments = list(pool.map(lambda i: top_comments(i["url"]) if i["platform"] == "youtube" else [], items))
    now = time.time()
    cards = []
    for n, (i, c) in enumerate(zip(items, comments), start=1):
        cards.append({"id": n, "platform": i["platform"], "kind": i.get("kind"), "channel": i.get("channel"),
                      "title": i.get("title"), "views": i.get("views"), "likes": i.get("likes"),
                      "comments": i.get("comments"), "length_s": i.get("duration"),
                      "age_hours": round((now - i["published"]) / 3600, 1) if i.get("published") else None,
                      "description": (i.get("description") or "")[:400], "top_comments": c})
    answers = brain.pick_videos(cards, thumbs, topic=s.get("topic") or "", game=s.get("game") or "")
    got = 0
    for n, i in enumerate(items, start=1):
        a = answers.get(n)
        if a:
            i["pick"] = a
            got += 1
    return got


# ---------------------------------------------------------------- what the page sees and does
def public(uid=None) -> dict:
    s = settings(uid)
    items = found(uid)
    _mark_clipped(items)
    best = ranked(items, s)
    clipped = sorted((i for i in items if i.get("job")), key=lambda i: -(i.get("seen") or 0))[:30]
    keep = ("id", "platform", "kind", "url", "title", "channel", "views", "likes", "comments", "duration",
            "published", "score", "pick", "job", "found_by")
    return {"settings": s, "sources": SOURCES, "state": state(uid), "ai_ready": config.ai_ready(),
            "items": [{k: i.get(k) for k in keep} | {"thumb": thumb_path(i["id"], uid).is_file()} for i in best[:150]],
            "clipped": [{k: i.get(k) for k in keep} for i in clipped],
            "hidden": sum(1 for i in items if i.get("hidden")),
            "turned_down": sum(1 for i in items if (i.get("pick") or {}).get("score", 100) < int(s.get("picker_min", 30))
                               and not i.get("job") and not i.get("hidden"))}


def get_items(ids) -> list:
    want = {str(x) for x in ids or []}
    return [i for i in found() if i["id"] in want]


def mark(ids, **kw):
    """Hide finds, or note the video they became."""
    want = {str(x) for x in ids or []}
    items = found()
    for i in items:
        if i["id"] in want:
            i.update(kw)
    _save_found(items)
    ctx.bump()


def top(n: int) -> list:
    """The best `n` finds still to decide on."""
    return ranked(found(), settings())[:max(0, int(n))]

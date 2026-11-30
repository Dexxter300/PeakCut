"""What came over from gta6-clips: finding videos without keys and ranking them, the AI's look before downloading,
spotting a video added twice, robust loudness, the stricter editor with three hooks, and the smart edit (pauses cut,
zooms, a slow replay). Runs against the code directly, with its own empty data folder and no AI service."""
import json, os, subprocess, sys, tempfile, time
os.environ["PEAKCUT_DATA"] = tempfile.mkdtemp(prefix="pc-merge-"); os.environ["DATABASE_URL"] = ""
sys.path.insert(0, ".")
import numpy as np
from studio import ai, brain, config, ctx, hunt, jobs, media, montage, render
fails = []
def check(n, got, want=True):
    ok = want(got) if callable(want) else got == want
    print(("PASS " if ok else "FAIL ") + n + ("" if ok else f"   got {got!r}")); ok or fails.append(n)

# ---- one video, many addresses
cu = media.canonical_url
check("youtu.be and watch?v= are the same video", cu("https://youtu.be/abcDEF12345?t=40"), cu("https://www.youtube.com/watch?v=abcDEF12345&feature=share"))
check("a Short is the same video too", cu("https://m.youtube.com/shorts/abcDEF12345"), cu("https://youtube.com/watch?v=abcDEF12345"))
check("a Twitch clip under the channel is the clips.twitch.tv clip", cu("https://www.twitch.tv/lacy/clip/FunnyClip-abc"), cu("https://clips.twitch.tv/FunnyClip-abc"))
check("two different videos stay different", cu("https://youtu.be/aaaaaaaaaaa") != cu("https://youtu.be/bbbbbbbbbbb"))

# ---- a video added twice
with ctx.as_user("u_test"):
    j = jobs.create({"type": "url", "url": "https://www.youtube.com/watch?v=abcDEF12345", "name": "x"}, {}, enqueue=False)
    check("the same link written differently is noticed", (jobs.already_added("https://youtu.be/abcDEF12345") or {}).get("id"), j["id"])
    check("another part of the same video is not a repeat", jobs.already_added("https://youtu.be/abcDEF12345", options={"range_start": 600}), None)
    check("another video is not a repeat", jobs.already_added("https://youtu.be/zzzzzzzzzzz"), None)
    f = os.path.join(os.environ["PEAKCUT_DATA"], "a.bin")
    open(f, "wb").write(os.urandom(3_000_000))
    fp = media.file_fingerprint(f)
    check("a file's fingerprint is stable", media.file_fingerprint(f), fp)
    j["source"]["fingerprint"] = fp
    check("the same file added again is noticed", (jobs.already_added(fingerprint=fp) or {}).get("id"), j["id"])

# ---- settings for finding videos
with ctx.as_user("u_test"):
    s = hunt.clean_settings({"twitch_channels": "https://www.twitch.tv/Lacy\n@xQc\nbad name!!", "hours": "9999",
                             "sources": ["twitch", "nonsense"], "min_views": {"youtube": "500"}})
    check("channels typed as links or @names become plain names", s["twitch_channels"], ["lacy", "xqc"])
    check("numbers are kept in range", s["hours"], 24 * 14)
    check("unknown places to search are dropped", s["sources"], ["twitch"])
    check("minimum views are numbers", s["min_views"]["youtube"], 500)
    try:
        hunt.clean_settings({"hours": "lots"}); check("a word where a number goes is refused", False)
    except ValueError:
        check("a word where a number goes is refused", True)

# ---- ranking
now = time.time()
base = {"platform": "youtube", "kind": "video", "duration": 300, "published": now - 3600 * 10}
d = hunt.DEFAULTS
viral = dict(base, title="GTA 6 physics are broken", views=900_000, likes=60_000, comments=4000)
quiet = dict(base, title="GTA 6 physics are broken", views=25_000, likes=300)
comp = dict(base, title="GTA 6 funny moments compilation #3", views=900_000, likes=20_000)
risky = dict(base, title="GTA 6 money glitch unlimited", views=900_000, likes=20_000)
clip = dict(base, platform="twitch", kind="clip", title="he fell out of the plane", views=20_000, duration=40)
check("more views per hour ranks higher", hunt.score(viral, d, now) > hunt.score(quiet, d, now))
check("a compilation by another channel ranks lower", hunt.score(viral, d, now) > hunt.score(comp, d, now))
check("a money glitch ranks far lower", hunt.score(risky, d, now) < hunt.score(comp, d, now))
check("a streamer's own clip gets its bonus", hunt.score(clip, d, now) > hunt.score(dict(clip, kind="video"), d, now))
good = dict(quiet, pick={"score": 95}); bad = dict(viral, pick={"score": 35})
check("the AI's opinion weighs most", hunt.score(good, d, now) > hunt.score(dict(quiet), d, now) + 3)
items = [dict(viral, id="a"), dict(quiet, id="b", pick={"score": 10}), dict(clip, id="c", hidden=True), dict(comp, id="d", job="j1")]
check("the AI's no, hidden and clipped videos leave the list", [i["id"] for i in hunt.ranked(items, d)], ["a"])
check("an English title passes", hunt.english_title("He was SO locked in"), True)
check("a Russian title does not", hunt.english_title("Смешные моменты GTA 6"), False)
check("an 18+ title is never kept", hunt.nsfw({"title": "GTA 6 nude mod"}, d), True)

# ---- the search itself, with the sites faked
with ctx.as_user("u_test"):
    fake = [{"platform": "twitch", "kind": "clip", "url": "https://www.twitch.tv/lacy/clip/One-abc", "title": "he flew",
             "channel": "lacy", "views": 5000, "duration": 30, "published": now - 7200, "thumbnail": ""}]
    old = dict(hunt.COLLECTORS)
    hunt.COLLECTORS.update(twitch=lambda s, h: fake, youtube=lambda s, h: [], kick=lambda s, h: [])
    hunt.start(["twitch"])
    for _ in range(50):
        if not hunt.state()["running"]:
            break
        time.sleep(0.1)
    pub = hunt.public()
    check("a search finishes on its own", pub["state"]["running"], False)
    check("what it found is listed", [i["title"] for i in pub["items"]], ["he flew"])
    iid = pub["items"][0]["id"]
    hunt.mark([iid], hidden=True)
    check("a hidden video stays hidden", hunt.public()["items"], [])
    hunt.COLLECTORS.update(old)
    try:
        hunt.start([]); check("a search with nowhere to look is refused", False)
    except ValueError:
        check("a search with nowhere to look is refused", True)

# ---- the AI's look before downloading (a fake AI)
cards = [{"id": 1, "title": "a"}, {"id": 2, "title": "b"}]
real_ready, real_call, real_models, real_see = config.ai_ready, ai.call, ai.models, ai.see
config.ai_ready = lambda: True
ai.models = lambda: ["fake-model"]
ai.see = lambda *a, **k: ("not json at all", 0, 0)                 # a service that cannot look at pictures
ai.call = lambda model, prompt, schema, timeout=None: ([{"id": 1, "score": 88, "kind": "streamer_moment", "reason": "the comments quote it"},
                                                        {"id": 7, "score": 99, "reason": "no such video"}], 10, 5)
got = brain.pick_videos(cards, [b"\xff\xd8x", b"\xff\xd8y"], topic="GTA 6")
check("without pictures the AI is asked with words, and answers are kept", got.get(1, {}).get("score"), 88)
check("an answer about a video that is not there is dropped", 7 in got, False)
ai.see = lambda *a, **k: ('[{"id": 2, "score": 140, "reason": "x"}]', 5, 5)
check("a picture-reading answer is used, and scores are kept in range", brain.pick_videos(cards, [b"1", b"2"]).get(2, {}).get("score"), 100)

# ---- robust loudness: a scream stands out in a stream with silent pauses
db = np.full(300, -30.0); db[::7] = -100.0; db[150] = -12.0
z = brain.loud_zscore(db)
old_z = (db[150] - np.median(db)) / db.std()
check("a scream between silent pauses is clearly loud now", z[150] > 5, True)
check("...where the old way barely noticed it", old_z < 1.5, True)
check("silent seconds do not look like events", float(z.min()) > -30)
check("steady sound stays near zero", abs(float(np.median(z))) < 0.01)
check("reaction words are counted", brain.shout_hits("no way bro what [laughter]") >= 4)
check("ordinary speech has none", brain.shout_hits("we should go to the bank now"), 0)
lines = brain.make_lines([{"w": w, "s": i * 0.4, "e": i * 0.4 + 0.3} for i, w in enumerate("oh no way what was that".split())])
check("a line with reaction words is marked for the AI", "(SHOUT)" in brain._fmt(lines))

# ---- the editor: three hooks, a scene, new kinds of clip
t = brain._tidy({"hook": "He was so locked in", "hook_variants": ["He was so locked in", "Bro had one job", "Watch his thumb", ""],
                 "scene": "He says he is focused, presses the wrong button and falls out of the plane.", "category": "bug",
                 "score": 85, "title": "t", "description": "d", "hashtags": []}, 0, 20)
check("the hook variants come back, chosen one first, no repeats", t["hook_variants"], ["HE WAS SO LOCKED IN", "BRO HAD ONE JOB", "WATCH HIS THUMB"])
check("the scene is kept", t["scene"].startswith("He says"))
check("bug is a kind of clip now", t["category"], "bug")
check("the prompt still keeps the transcript inside its tags", brain.RULES.count("</transcript>"), 1)
check("the prompt has the hook techniques", "NEVER give the payoff away" in brain.RULES and "hook_variants" in brain.RULES)
fb = brain.fallback_by_loudness(np.r_[np.full(50, -30.0), [-5.0], np.full(50, -30.0)],
                                [{"w": "what", "s": 49.5, "e": 50.0}, {"w": "hi", "s": 40, "e": 40.3}], 1, 60, 101.0, 15)
check("without an AI the clip holds the cause before the peak", fb and fb[0]["start"] < 50 - 10 and fb[0]["end"] > 52)
config.ai_ready, ai.call, ai.models, ai.see = real_ready, real_call, real_models, real_see

# ---- the smart edit plan, made safe
words = [{"w": w, "s": float(i), "e": i + 0.6} for i, w in enumerate("so this car is just sitting here and then boom".split())]
p = montage.sanitize({"start": -50, "end": 400, "cuts": [[1.2, 1.4], [3.0, 6.0], [6.5, 7.0], ["x", 1]],
                      "zooms": [{"t": 4.5, "dur": 1}, {"t": 8, "amount": 9, "fx": 3}, {"t": 8.5}, {"t": 99}],
                      "replay": {"enabled": True, "from": 8.0, "to": 9.6, "speed": 0.1, "position": "after"},
                      "emphasis": ["BOOM!", "car"]}, 2.0, 12.0, 5, 30, 0, 20, words)
check("bounds move at most 8 seconds and stay inside the video", (p["start"], p["end"]), (0.0, 20.0))
check("too-short cuts are dropped and close ones joined", p["cuts"], [[3.0, 7.0]])
check("a zoom inside a cut is dropped, the strength kept in range", [(z["t"], z["amount"]) for z in p["zooms"]], [(8.0, 0.35)])
check("a replay's speed is kept in range", p["replay"]["speed"], 0.35)
check("key words are cleaned", p["emphasis"], ["boom", "car"])
locked = montage.sanitize({"start": 0, "end": 30}, 2.0, 12.0, 5, 30, 0, 20, words, shift=0.0)
check("bounds set by hand never move", (locked["start"], locked["end"]), (2.0, 12.0))
check("a plan with nothing in it has no effect", montage.has_effect({"cuts": [], "zooms": [], "replay": None}), False)
segs = montage.timeline({"cuts": [[3.0, 5.0]], "replay": {"from": 7.0, "to": 8.0, "speed": 0.5, "position": "after"}}, 0.0, 10.0)
check("the timeline: kept pieces with the replay after its payoff", [(s.a, s.b, s.replay) for s in segs],
      [(0.0, 3.0, False), (5.0, 8.0, False), (7.0, 8.0, True), (8.0, 10.0, False)])
check("the edited length counts the slow replay twice as long", montage.total_len(segs), 3 + 3 + 2 + 2)
mw = montage.map_words(segs, [{"w": "a", "s": 1.0, "e": 1.5}, {"w": "gone", "s": 3.5, "e": 4.0}, {"w": "b", "s": 9.0, "e": 9.5}])
check("captions follow the cuts and skip the replay", [(w["w"], w["s"]) for w in mw], [("a", 1.0), ("b", 9.0)])
ap = montage.auto_plan(words + [{"w": "later", "s": 15.0, "e": 15.5}], 0.0, 18.0, [0.0] * 36, 0.0, 5)
check("without the AI a long silent pause is cut", ap["cuts"] and ap["cuts"][0][0] > 9.6 and ap["cuts"][0][1] < 15.0)
sh = montage.shifted(p, -2.0)
check("a plan moves onto a piece of the video and back", montage.shifted(sh, 2.0)["cuts"], p["cuts"])

# ---- the smart edit, rendered for real
src = os.path.join(os.environ["PEAKCUT_DATA"], "src.mp4")
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:d=14",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=14", "-c:v", "libx264", "-preset", "ultrafast",
                "-c:a", "aac", "-shortest", src], check=True)
plan = montage.sanitize({"start": 1, "end": 13, "cuts": [[4.0, 6.0]], "zooms": [{"t": 7.0, "dur": 1.2, "amount": 0.2}],
                         "replay": {"from": 9.0, "to": 10.5, "speed": 0.5}}, 1.0, 13.0, 5, 30, 0, 14)
out = os.path.join(os.environ["PEAKCUT_DATA"], "out")
cw = [{"w": w, "s": 1.0 + i, "e": 1.6 + i} for i, w in enumerate("one two three four five six seven eight nine ten".split())]
r = render.render_clip(media.Path(src), media.Path(out), "c1", {"start": 1.0, "end": 13.0, "edit": plan, "hook": "WAIT",
                                                                  "layout": "blur", "style": "bounce"}, cw, 640, 360)
dur = media.probe(media.Path(out) / r["file"])["duration"]
want = 12 - 2 + 1.5 / 0.5
check("the edited clip is as long as the plan says", abs(dur - want) < 0.6, True)
plain = render.render_clip(media.Path(src), media.Path(out), "c2", {"start": 1.0, "end": 13.0, "edit": plan, "smart_edit": False,
                                                                      "hook": "WAIT", "layout": "blur", "style": "bounce"}, cw, 640, 360)
check("with smart edit off the clip is the plain cut", abs(media.probe(media.Path(out) / plain["file"])["duration"] - 12) < 0.6, True)
ass = open(os.path.join(out, "c1.ass"), encoding="utf-8").read()
check("captions of a cut part are not drawn", "FIVE" not in ass.upper().split("CAP,")[-1] or "SIX" not in ass)

print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)

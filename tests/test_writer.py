"""The hook writer (the second AI), with the network replaced: it is asked with the master prompt, the creator's
brief, the clip's words and the frames; its answer lands on the clip; what the creator fixed is kept; and any
failure leaves the first AI's text in place. Nothing leaves this machine and no key is needed."""
import json
import os
import sys
import tempfile

os.environ["PEAKCUT_DATA"] = tempfile.mkdtemp(prefix="pc-writer-")
os.environ["DATABASE_URL"] = ""
sys.path.insert(0, ".")
from studio import ai, auth, creators, ctx, db, writer  # noqa: E402

db.init()
fails = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {extra}" if extra and not ok else ""))
    ok or fails.append(name)


class Reply:
    def __init__(self, status, data):
        self.status_code, self._data, self.text, self.headers = status, data, json.dumps(data), {}

    def json(self):
        return self._data


ANSWER = {"hook": "HE DIDN'T SEE IT COMING", "title": "Lacy gets ambushed in Vice City", "description": "Wait for it.",
          "hashtags": ["#gta6", "lacy", "vice city"], "why": "Curiosity."}
seen, mode = [], {"status": 200}


def fake_post(url, json=None, headers=None, timeout=None, **_k):  # noqa: A002
    seen.append((url, json, headers or {}))
    if mode["status"] != 200:
        return Reply(mode["status"], {"error": {"message": "quota exceeded"}})
    if url.endswith("/messages"):
        return Reply(200, {"content": [{"type": "text", "text": globals()["json_mod"].dumps(ANSWER)}],
                           "usage": {"input_tokens": 900, "output_tokens": 60}})
    if url.endswith(":generateContent"):
        return Reply(200, {"candidates": [{"content": {"parts": [{"text": globals()["json_mod"].dumps(ANSWER)}]}}],
                           "usageMetadata": {"promptTokenCount": 900, "totalTokenCount": 960}})
    return Reply(200, {"choices": [{"message": {"content": globals()["json_mod"].dumps(ANSWER)}}],
                       "usage": {"prompt_tokens": 900, "completion_tokens": 60}})


json_mod = json
writer.httpx.post = fake_post
writer.frames = lambda *a, **k: [b"\xff\xd8jpeg1", b"\xff\xd8jpeg2"]

u = auth.local_user()
ctx.set_uid(u.id)
cr = creators.create({"name": "Lacy", "channel": "https://www.twitch.tv/lacy",
                      "hook_brief": "Always tag #lacyclips.\nNever say 'insane'."})
check("the creator's brief is kept with its line breaks", "\n" in (creators.get(cr["id"]) or {}).get("hook_brief", ""))

WORDS = [{"w": w, "s": float(i), "e": float(i) + 0.5} for i, w in enumerate(
    "okay so we go in here and oh my god he is right behind me no no no".split())]


def clip(**kw):
    return dict({"id": "clip001", "start": 4.0, "end": 14.0, "score": 85, "hook": "GTA 6 DRAMA",
                 "title": "GTA 6 Intense Gunfight Chaos", "description": "draft", "hashtags": ["gta6"],
                 "category": "funny", "reason": "loud"}, **kw)


job = {"creator": cr["id"], "title": "GTA 6 MARATHON", "uploader": "Lacy", "game": "GTA VI", "options": {}}

# off: nothing is asked
c = clip()
check("off: nothing changes", writer.improve(job, c, WORDS, "x.ts") is False and c["hook"] == "GTA 6 DRAMA" and not seen)

writer.save({"enabled": True, "provider": "anthropic", "models": "claude-x, claude-y", "key": "sk-test-1234567890", "frames": True})
check("the key is never shown to the page", "sk-test" not in json.dumps(writer.public()))
c = clip()
ok = writer.improve(job, c, WORDS, "x.ts")
url, body, headers = seen[-1]
text = next(p["text"] for p in body["messages"][0]["content"] if p["type"] == "text")
pics = [p for p in body["messages"][0]["content"] if p["type"] == "image"]
check("on: the writer answers and the clip takes its text", ok and c["hook"] == ANSWER["hook"] and c["title"] == ANSWER["title"]
      and c["description"] == "Wait for it.", str(c))
check("hashtags are cleaned", c["hashtags"] == ["gta6", "lacy", "vicecity"], str(c["hashtags"]))
check("the first AI's draft is kept for comparison", c["writer"]["draft"]["hook"] == "GTA 6 DRAMA")
check("Claude is asked at /messages with the writer's key", url.endswith("/messages") and headers.get("x-api-key") == "sk-test-1234567890")
check("the frames are sent", len(pics) == 2)
check("the master prompt is in the prompt", "HOOK (the big text" in text)
check("the creator's brief is in the prompt", "#lacyclips" in text and "<creator_brief>" in text)
check("the clip's words and the words before it are in the prompt",
      "right behind me" in text and "<before_clip>" in text and "okay so we" in text)
check("the draft is shown", "GTA 6 Intense Gunfight Chaos" in text)

# what the person fixed on Setup is kept
c = clip(hook="CAMPAIGN LINE", fixed_description=True, description="#LACY #gta6")
writer.improve(dict(job, options={"hook_text": "CAMPAIGN LINE"}), c, WORDS, "x.ts")
check("their own big text stays the hook", c["hook"] == "CAMPAIGN LINE")
check("their own description stays", c["description"] == "#LACY #gta6")
check("the title is still rewritten", c["title"] == ANSWER["title"])

# a failure costs nothing
writer.time.sleep = lambda s: None
mode["status"] = 500
c = clip()
n = len(seen)
check("a failing writer leaves the first AI's text", writer.improve(job, c, WORDS, "x.ts") is False and c["hook"] == "GTA 6 DRAMA"
      and "error" in c["writer"])
check("every model in the list is tried", len(seen) - n == 2)
check("the key does not leak into the error", "sk-test" not in c["writer"]["error"])
mode["status"] = 200

# other services
writer.save({"enabled": True, "provider": "openrouter", "models": "anthropic/claude", "key": "or-key-1234567890"})
c = clip()
writer.improve(job, c, WORDS, "x.ts")
url, body, headers = seen[-1]
check("OpenRouter: chat/completions with pictures as image_url", url.endswith("/chat/completions")
      and any(p.get("type") == "image_url" for p in body["messages"][0]["content"]) and c["hook"] == ANSWER["hook"])
writer.save({"enabled": True, "provider": "gemini", "models": "gemini-pro", "key": "gm-key-1234567890", "frames": False})
c = clip()
writer.improve(job, c, WORDS, "x.ts")
url, body, headers = seen[-1]
check("Gemini: generateContent, and no pictures when frames are off", url.endswith("gemini-pro:generateContent")
      and len(body["contents"][0]["parts"]) == 1 and c["hook"] == ANSWER["hook"])

# settings
try:
    writer.save({"enabled": True, "provider": "openai", "models": "", "key": "x" * 20})
    check("turning it on without a model is refused", False)
except ValueError:
    check("turning it on without a model is refused", True)
writer.save({"enabled": True, "provider": "gemini", "models": "gemini-pro", "master": writer.DEFAULT_MASTER})
check("the key is kept when the page sends none", writer.current()["key"] == "gm-key-1234567890")
check("the built-in master prompt is not stored as a custom one", not writer.public()["custom_master"])
writer.save({"enabled": False, "provider": "gemini", "models": "gemini-pro", "master": "Short custom rules."})
check("a custom master prompt is kept", writer.current()["master"] == "Short custom rules." and writer.public()["custom_master"])
check("off again", not writer.active())

print(f"\n{len(fails)} failed" if fails else "\nAll writer tests passed")
sys.exit(1 if fails else 0)

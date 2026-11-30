"""Диагностика записи стрима PeakCut. Запуск:  python diag_live.py https://www.twitch.tv/lacy"""
import shutil, subprocess, sys, time, os
url = sys.argv[1] if len(sys.argv) > 1 else "https://www.twitch.tv/lacy"
print("ffmpeg:", shutil.which("ffmpeg"))
try:
    print(subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0])
except Exception as e:
    print("ffmpeg не запускается:", e)
import yt_dlp
print("yt-dlp:", yt_dlp.version.__version__)
from studio import live
info = live.resolve(url)
print("Стрим найден:", info["title"][:80])
print("Адресов потока:", len(info["urls"]), "|", info["urls"][0][:90], "...")
out = "diag_test.ts"
cmd = ["ffmpeg", "-y", "-v", "info", "-rw_timeout", "15000000"]
for u in info["urls"]:
    cmd += ["-i", u]
cmd += ["-t", "20", "-c", "copy", out]
print("\nПишу 20 секунд стрима (до 60 с ожидания)...")
t = time.time()
try:
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=60)
    log = p.stderr
except subprocess.TimeoutExpired as e:
    log = (e.stderr or b"").decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
    print("!!! ffmpeg завис и не закончил за 60 секунд")
print(f"Прошло {time.time()-t:.0f} с, размер файла: {os.path.getsize(out) if os.path.exists(out) else 0} байт")
print("\n--- последние строки ffmpeg ---")
print("\n".join(log.splitlines()[-25:]))

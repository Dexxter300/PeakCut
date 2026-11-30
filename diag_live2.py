"""Повторяет ровно ту команду, которой PeakCut пишет стрим. Запуск:  python diag_live2.py https://www.twitch.tv/lacy"""
import subprocess, sys, time, os, threading, tempfile
from pathlib import Path
url = sys.argv[1] if len(sys.argv) > 1 else "https://www.twitch.tv/lacy"
from studio import live, media
info = live.resolve(url)
print("Стрим найден:", info["title"][:60])

def attempt(buf: Path, label: str):
    buf.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "info", "-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "10"]
    for u in info["urls"]:
        cmd += ["-i", u]
    a_in = "1:a:0" if len(info["urls"]) > 1 else "0:a:0"
    cmd += ["-map", "0:v:0", "-map", a_in, "-c", "copy", "-f", "segment", "-segment_time", "6",
            "-reset_timestamps", "1", "-segment_format", "mpegts", "-segment_list", "p01.csv",
            "-segment_list_type", "csv", "p01_%05d.ts",
            "-map", a_in, "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"]
    print(f"\n=== {label}: {buf}")
    err = buf / "diag_ffmpeg.log"
    with open(err, "wb") as e:
        try:
            p = subprocess.Popen(cmd, cwd=buf, stdout=subprocess.PIPE, stderr=e, creationflags=media.NO_WINDOW)
        except Exception as ex:
            print("!!! ffmpeg не запустился:", repr(ex)); return
        got, t0 = 0, time.time()
        stop = threading.Timer(25, p.terminate); stop.start()
        while True:
            d = p.stdout.read(32000)
            if not d: break
            got += len(d)
        stop.cancel(); p.wait()
    print(f"Звука получено: {got/32000:.1f} с за {time.time()-t0:.0f} с, код выхода ffmpeg: {p.returncode}")
    print("Файлы в буфере:", sorted(x.name for x in buf.iterdir())[:8])
    lines = err.read_text("utf-8", "replace").splitlines()
    keep = [l for l in lines if "Opening '" not in l and not l.startswith("frame=") and "size=" not in l]
    print("--- ffmpeg (без строк загрузки) ---"); print("\n".join(keep[-30:]))

attempt(Path("data") / "diag_buffer", "Папка PeakCut (OneDrive)")
attempt(Path(tempfile.gettempdir()) / "peakcut_diag_buffer", "Временная папка Windows")

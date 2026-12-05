# -*- coding: utf-8 -*-
"""음악 시각표: 기계가 잰 비트·마디·마디별 음량(+선택: 트랙 분리별 음량). describe.py 가 Gemini 에게 '정확한 시각'으로 넘긴다.
  python musicmap.py <소리파일> [--stems] [--json out.json]
  - beat_this(CPJKU, MIT): 비트·마디 첫 박. CPU 로 30초 곡 약 10초.
  - demucs htdemucs(MIT): drums·bass·vocals·other 분리. CPU 로 30초 곡 약 30초. --stems 일 때만.
  환경: torch(CPU) + beat-this (+ demucs) 가 설치된 파이썬. describe.py 는 MUSICMAP_PYTHON 환경변수로 그 파이썬을 지정한다.
"""
import sys, os, json, argparse, subprocess, tempfile, shutil
import numpy as np
for _s in (sys.stdout, sys.stderr):
    try: _s.reconfigure(encoding="utf-8")
    except Exception: pass
SR = 22050


def load(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def db(x):
    return float(20 * np.log10(max(np.sqrt(np.mean(x * x)) if len(x) else 0.0, 1e-6)))


def bar_rms(x, edges):
    return [round(db(x[int(a * SR):int(b * SR)]), 1) for a, b in zip(edges[:-1], edges[1:])]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--stems", action="store_true"); ap.add_argument("--json")
    a = ap.parse_args()
    from beat_this.inference import File2Beats
    import warnings; warnings.filterwarnings("ignore")
    tmp = tempfile.mkdtemp()
    try:
        wav = os.path.join(tmp, "in.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a.file, "-vn", "-ac", "2", "-ar", "44100", wav], check=True)
        beats, downs = File2Beats(checkpoint_path="final0", device="cpu", dbn=False)(wav)
        x = load(wav); dur = len(x) / SR
        beats = [round(float(b), 2) for b in beats]; downs = [round(float(d), 2) for d in downs]
        bpm = round(60 / float(np.median(np.diff(beats))), 1) if len(beats) > 2 else None
        edges = [0.0] + [d for d in downs if 0.05 < d < dur - 0.05] + [round(dur, 2)]
        out = dict(file=os.path.basename(a.file), dur=round(dur, 2), bpm=bpm, beats=beats, downbeats=downs,
                   bars=[dict(start=s, end=e) for s, e in zip(edges[:-1], edges[1:])], rms_total=bar_rms(x, edges))
        if a.stems:
            subprocess.run([sys.executable, "-m", "demucs", "-n", "htdemucs", "-d", "cpu", "-j", "2", "-o", tmp, wav], check=True, capture_output=True)
            sd = os.path.join(tmp, "htdemucs", "in")
            out["rms_stems"] = {s: bar_rms(load(os.path.join(sd, s + ".wav")), edges) for s in ("drums", "bass", "vocals", "other")}
        # 음량이 크게 바뀌는 마디 경계(±4dB) = 구간 전환 후보
        r = out["rms_total"]; out["jumps"] = [dict(t=edges[i], from_db=r[i - 1], to_db=r[i]) for i in range(1, len(r)) if abs(r[i] - r[i - 1]) >= 4]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    js = json.dumps(out, ensure_ascii=False)
    if a.json: open(a.json, "w", encoding="utf-8").write(js)
    print(js)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""소리 설명: 소리를 직접 듣는 AI(Gemini)가 음악·목소리·효과음을 문장으로 설명한다. Claude 는 이 글을 읽는다.
  python describe.py <영상·소리 파일 ...> [--mode music|voice|sfx] [--brief "의도"] [--seg 시작-끝] [--out 폴더]
  - music: 악기·분위기·구간 흐름(초 단위)·강세·끝맺음·브리프와 어긋난 점
  - voice: 받아쓰기 + 발음 뭉개짐·억양·잡음·숨소리·끊김·감정 톤
  - sfx  : 소리의 재질·무게·길이·용도
  키: 환경변수 GEMINI_API_KEY, 없으면 .gemini_key 한 줄(이 파일은 공유·커밋 금지). 키 값은 출력하지 않는다.
  모델: 환경변수 GEMINI_MODEL, 없으면 쓸 수 있는 모델 중 최신 pro 를 자동 선택.
  초 단위 위치는 틀릴 수 있다 → 정확한 시각은 listen.py(신호 분석)로 다시 확인한다. 최종 곡 선택은 사람 귀.
  같은 곡도 돌릴 때마다 판정이 바뀔 수 있다 → 중요한 판단은 2회 돌려 겹치는 것만 믿는다.
  --brief 를 주면 먼저 브리프 없이 듣고, 그다음 브리프와 비교한다(브리프 시각을 따라 읊는 편향 방지).
"""
import sys, os, re, json, argparse, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
for _s in (sys.stdout, sys.stderr):
    try: _s.reconfigure(encoding="utf-8")
    except Exception: pass

PROMPTS = {
    "music": """이 음악을 직접 듣고 한국어로 설명해 줘. 영상 편집자가 BGM 을 고르고 컷을 맞추는 데 쓸 정보다.
1) 한 줄 요약(장르·분위기)
2) 들리는 악기·음색
3) 구간 흐름: 시작초-끝초 | 무슨 일이 일어나는지(악기 추가, 고조, 숨 고르기, 전조 등)
4) 강세·전환점: 초 | 종류(드럼 히트, 화음 착지, 상승 끝 등) — 컷을 맞출 만한 순간
5) 시작과 끝: 어떻게 시작하고 어떻게 끝나는지(자연스러운 여운인지, 뚝 끊기는지, 앞뒤 무음)
6) 거슬리거나 품질이 떨어지는 곳: 초 | 문제(어색한 이음새, 찌그러짐, 반복 루프 티, AI 생성 특유의 뭉개짐, 템포 흔들림)
7) 브리프와 비교: 의도에 맞는 점 / 어긋난 점 (브리프가 없으면 생략)
추측이면 추측이라고 적고, 초는 소수점 한 자리까지.""",
    "voice": """이 목소리를 직접 듣고 한국어로 검수해 줘.
1) 받아쓰기(문장마다 대략 시작초)
2) 화자: 성별·연령대·톤, 화자가 바뀌는지
3) 문제 목록: 초 | 종류(발음 뭉개짐, 음절 잘림, 억양 어색, 숨소리·입소리, 잡음·울림, 갑작스러운 음량 변화, 말 끊김) | 심각도(상·중·하)
4) 감정 톤이 브리프와 맞는지 (브리프가 없으면 생략)
5) 다시 녹음·생성이 필요한 문장""",
    "sfx": """이 효과음을 직접 듣고 한국어로 설명해 줘.
1) 무슨 소리인지(재질·동작)
2) 무게감·밝기·길이·꼬리(여운)
3) 어울리는 장면, 어울리지 않는 장면
4) 휘시(스윽)·뽕 같은 가벼운 소리인지 여부
5) 품질 문제(잡음, 잘림, 클리핑)""",
}


def key():
    k = os.environ.get("GEMINI_API_KEY", "").strip()
    if not k:
        for p in (os.path.join(HERE, ".gemini_key"), os.path.join(HERE, ".gemini_key.txt")):
            if os.path.exists(p): k = open(p, encoding="utf-8-sig").read().strip(); break
    if not k: sys.exit("Gemini 키가 없습니다: 환경변수 GEMINI_API_KEY 또는 .gemini_key 에 넣어 주세요.")
    return k


def pick_model(client):
    m = os.environ.get("GEMINI_MODEL")
    if m: return m
    names = []
    for x in client.models.list():
        n = x.name.split("/")[-1]
        acts = getattr(x, "supported_actions", None) or []
        if "generateContent" in acts and n.startswith("gemini-") and "pro" in n and not re.search(r"tts|image|live|embed|audio-dialog", n):
            names.append(n)
    if not names: sys.exit("쓸 수 있는 Gemini pro 모델을 찾지 못했습니다. GEMINI_MODEL 로 지정해 주세요.")
    def ver(n):
        v = re.search(r"gemini-(\d+(?:\.\d+)?)", n); stable = 0 if re.search(r"preview|exp", n) else 1
        return (float(v.group(1)) if v else 0, stable, -len(n))
    return sorted(names, key=ver)[-1]


VENV_PY = os.environ.get("MUSICMAP_PYTHON", sys.executable)  # python with beat-this (+demucs) installed


def music_map(src, stems):
    """기계가 잰 비트·마디·마디별 음량 → Gemini 프롬프트용 글. 환경이 없으면 None."""
    try:
        subprocess.run([VENV_PY, "-c", "import beat_this"], check=True, capture_output=True)
    except Exception: return None, None
    cmd = [VENV_PY, os.path.join(HERE, "musicmap.py"), src] + (["--stems"] if stems else [])
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0: print("musicmap 실패(시각표 없이 진행):", r.stderr[-300:], flush=True); return None, None
    m = json.loads(r.stdout.strip().splitlines()[-1])
    rows = []
    for i, b in enumerate(m["bars"]):
        row = "%5.2f-%5.2f  %6.1fdB" % (b["start"], b["end"], m["rms_total"][i])
        if "rms_stems" in m: row += "  " + " ".join("%s %.0f" % (k, v[i]) for k, v in m["rms_stems"].items())
        rows.append(row)
    txt = ("아래는 측정 프로그램이 잰 정확한 시각표다(BPM %s, 길이 %.2f초). 마디 단위, 음량은 dBFS%s.\n%s\n"
           "구간 경계·강세·전환점의 시각은 반드시 이 표의 마디 시작 시각 중에서 골라 적어라. 표에 없는 시각을 지어내지 마라. "
           "표의 음량 변화와 네 귀가 다르게 들리면 그렇다고 적어라."
           % (m["bpm"], m["dur"], " (drums/bass/vocals/other = 분리한 트랙별 음량, -60 이하는 사실상 없음)" if "rms_stems" in m else "", "\n".join(rows)))
    return txt, m


def to_mp3(src, seg):
    fd, out = tempfile.mkstemp(suffix=".mp3"); os.close(fd)
    cmd = ["ffmpeg", "-v", "error", "-y"]
    if seg:
        a, b = [float(x) for x in seg.split("-")]; cmd += ["-ss", str(a), "-t", str(b - a)]
    cmd += ["-i", src, "-vn", "-ac", "2", "-ar", "44100", "-b:a", "192k", out]
    subprocess.run(cmd, check=True); return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+"); ap.add_argument("--mode", default="music", choices=list(PROMPTS))
    ap.add_argument("--brief", default=""); ap.add_argument("--seg", default=None); ap.add_argument("--out", default=None)
    ap.add_argument("--stems", action="store_true", help="music: Demucs 트랙 분리 음량까지 시각표에 넣기(+30초)")
    ap.add_argument("--nomap", action="store_true", help="music: 기계 시각표 없이 Gemini 귀로만")
    a = ap.parse_args()
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=key()); model = pick_model(client)
    print("model:", model, flush=True)
    for f in a.files:
        mp3 = to_mp3(f, a.seg)
        mtxt, mmap = (None, None)
        if a.mode == "music" and not a.nomap:
            mtxt, mmap = music_map(mp3, a.stems)
            if mmap: print("시각표: BPM %s, 마디 %d개%s" % (mmap["bpm"], len(mmap["bars"]), ", 트랙 분리 포함" if a.stems else ""), flush=True)
        try:
            data = open(mp3, "rb").read()
            def ask(prompt):
                try:
                    r = client.models.generate_content(model=model, contents=[types.Part.from_bytes(data=data, mime_type="audio/mpeg"), prompt])
                except Exception as e:
                    code = getattr(e, "code", None)
                    if code == 402: sys.exit("Gemini 선불 잔액이 없습니다(402). AI Studio 결제 화면에서 충전하거나, 결제 없는 무료 프로젝트의 키로 바꿔 주세요.")
                    if code == 429: sys.exit("Gemini 사용 한도 초과(429). 잠시 뒤 다시 하거나 GEMINI_MODEL 로 flash 모델을 지정해 주세요.")
                    raise
                return r.text or ""
            # 1차는 브리프 없이 듣는다: 브리프(영상 구간 시각)를 같이 주면 그 시각을 그대로 따라 읊는다
            text = ask(PROMPTS[a.mode] + ("\n\n" + mtxt if mtxt else ""))
            if mmap: text = "기계 측정: BPM %s · 마디 첫 박 %s\n\n" % (mmap["bpm"], ", ".join("%.2f" % d for d in mmap["downbeats"])) + text
            if a.brief:
                cmp_ = ask("아래는 이 소리를 의도를 모른 채 듣고 쓴 설명이다.\n---\n" + text + "\n---\n"
                           "의도(브리프): " + a.brief + "\n\n소리를 다시 듣고, 의도와 맞는 점·어긋난 점만 한국어로 짧게 적어 줘. "
                           "브리프에 적힌 시각에 맞춰 소리의 시각을 바꿔 말하지 말고, 들리는 시각 그대로 써라.")
                text += "\n\n## 브리프와 비교(2차)\n" + cmp_
        finally:
            os.remove(mp3)
        name = os.path.splitext(os.path.basename(f))[0] + ("_" + a.seg if a.seg else "")
        print("\n==== %s (%s) ====\n%s" % (name, a.mode, text), flush=True)
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            open(os.path.join(a.out, name + "_" + a.mode + ".md"), "w", encoding="utf-8").write("# %s\nmodel: %s\n\n%s\n" % (name, model, text))


if __name__ == "__main__":
    main()

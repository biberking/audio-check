# -*- coding: utf-8 -*-
"""소리 검사: 사람 귀 대신 음질 점수 + 화자 음높이 + 무음·클리핑 + 스펙트로그램 그림.
  python listen.py <영상·소리 파일 ...> [--out 폴더] [--seg 시작-끝 ...] [--tag 이름]
  - DNSMOS(사람 청취 평가를 흉내 낸 1~5점): SIG=목소리 자연스러움, BAK=배경 깨끗함, OVR=종합
    * BGM 이 섞인 완성본은 BAK 이 낮게 나온다 → 음질 판정은 '목소리만 있는 조각'으로 한다
  - F0: 말하는 사람 음높이 중앙값(남 ~90-150 / 여 ~170-260Hz) → 화자가 바뀌었는지 확인
  - 그림: <out>/<이름>.png (위 = 파형, 아래 = 멜 스펙트로그램 0~8kHz) → Read 로 직접 본다
"""
import sys, os, subprocess, argparse, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); FS = 16000
P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535]); P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
_sess = None


def load(path, a=None, b=None):
    cmd = ['ffmpeg', '-v', 'error']
    if a is not None: cmd += ['-ss', str(a), '-t', str(b - a)]
    # -ac 1 은 스테레오를 0.707씩 더해 3dB 크게(피크 0dB 초과로) 읽힌다 → 2채널로 받아 평균
    cmd += ['-i', path, '-vn', '-ac', '2', '-ar', str(FS), '-f', 'f32le', '-']
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32).reshape(-1, 2).mean(1).copy()


def dnsmos(x):
    global _sess
    if _sess is None:
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 2
        _sess = ort.InferenceSession(HERE + '/models/sig_bak_ovr.onnx', so, providers=['CPUExecutionProvider'])
    n = int(9.01 * FS); y = x
    if len(y) == 0: return None
    while len(y) < n: y = np.append(y, x)
    r = []
    for i in range(int(np.floor(len(y) / FS) - 9.01) + 1):
        s = y[i * FS:i * FS + n]
        if len(s) < n: continue
        g, k, o = _sess.run(None, {'input_1': s[np.newaxis, :].astype('float32')})[0][0]
        r.append((P_SIG(g), P_BAK(k), P_OVR(o)))
    return tuple(float(v) for v in np.mean(r, 0)) if r else None


def f0(x):
    import librosa
    if len(x) < FS // 4: return None
    f = librosa.yin(x, fmin=70, fmax=400, sr=FS, frame_length=1024, hop_length=160)
    e = librosa.feature.rms(y=x, frame_length=1024, hop_length=160)[0][:len(f)]; f = f[:len(e)]
    v = f[(e > max(e.max() * 0.25, 1e-4)) & (f > 75) & (f < 380)]
    return float(np.median(v)) if len(v) > 10 else None


def gaps(x, db=-45, mind=0.25):
    h = 160; e = np.array([np.sqrt(np.mean(x[i:i + 480] ** 2) + 1e-12) for i in range(0, max(1, len(x) - 480), h)])
    q = 20 * np.log10(e) < db; out = []; s = None
    for i, v in enumerate(np.append(q, False)):
        if v and s is None: s = i
        if not v and s is not None:
            if (i - s) * h / FS >= mind: out.append((round(s * h / FS, 2), round(i * h / FS, 2)))
            s = None
    return out


def picture(x, out, title, t0=0.0):
    import librosa, matplotlib
    matplotlib.use('Agg'); import matplotlib.pyplot as plt
    dur = len(x) / FS; w = min(30, max(10, dur * 0.45))
    fig, ax = plt.subplots(2, 1, figsize=(w, 6), gridspec_kw={'height_ratios': [1, 3]}, sharex=True)
    t = np.arange(len(x)) / FS + t0; ax[0].plot(t[::8], x[::8], lw=.4, color='#222'); ax[0].set_ylim(-1, 1); ax[0].set_title(title, fontsize=10)
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=x, sr=FS, n_fft=1024, hop_length=160, n_mels=128, fmax=8000), ref=1.0)
    ax[1].imshow(S, origin='lower', aspect='auto', extent=[t0, t0 + dur, 0, 128], vmin=-80, vmax=0, cmap='magma')
    mel = librosa.mel_frequencies(n_mels=128, fmax=8000); tk = [100, 300, 1000, 2000, 4000, 8000]
    ax[1].set_yticks([int(np.argmin(abs(mel - f))) for f in tk]); ax[1].set_yticklabels([f'{f}Hz' for f in tk])
    step = 1 if dur <= 30 else 2 if dur <= 70 else 5; ax[1].set_xticks(np.arange(np.ceil(t0), t0 + dur, step)); ax[1].set_xlabel('sec')
    for a in ax: a.grid(axis='x', color='w', alpha=.15, lw=.5)
    fig.tight_layout(); fig.savefig(out, dpi=90); plt.close(fig)


def check(path, out, a=None, b=None, name=None):
    x = load(path, a, b); name = name or os.path.splitext(os.path.basename(path))[0] + ('' if a is None else f'_{a:g}-{b:g}')
    rms = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12); pk = 20 * np.log10(np.abs(x).max() + 1e-12)
    e = np.sort(np.array([np.sqrt(np.mean(x[i:i + 800] ** 2) + 1e-12) for i in range(0, max(1, len(x) - 800), 800)]))
    floor = 20 * np.log10(np.mean(e[:max(1, len(e) // 10)])); loud = 20 * np.log10(np.mean(e[-max(1, len(e) // 10):]))
    rms, pk, floor, loud = float(rms), float(pk), float(floor), float(loud)
    m = dnsmos(x); r = dict(name=name, dur=round(len(x) / FS, 2), rms=round(rms, 1), peak=round(pk, 1), floor=round(floor, 1), snr=round(loud - floor, 1),
                            clip=int((np.abs(x) > 0.985).sum()), f0=None if (v := f0(x)) is None else round(v), gaps=gaps(x),
                            sig=m and round(m[0], 2), bak=m and round(m[1], 2), ovr=m and round(m[2], 2))
    png = os.path.join(out, name + '.png'); picture(x, png, f"{name}  SIG {r['sig']} BAK {r['bak']} OVR {r['ovr']}  F0 {r['f0']}Hz  floor {r['floor']}dB", a or 0.0); r['png'] = png
    return r


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('files', nargs='+'); ap.add_argument('--out', default='.'); ap.add_argument('--seg', nargs='*', default=[]); ap.add_argument('--tag', default='')
    A = ap.parse_args(); os.makedirs(A.out, exist_ok=True); R = []
    for f in A.files:
        if A.seg:
            for s in A.seg: a, b = map(float, s.split('-')); R.append(check(f, A.out, a, b, name=(A.tag + f'_{a:g}-{b:g}') if A.tag else None))
        else: R.append(check(f, A.out, name=A.tag or None))
    L = [f"{'name':<26}{'dur':>6}{'rms':>7}{'peak':>6}{'floor':>7}{'snr':>6}{'clip':>5}{'F0':>5}{'SIG':>6}{'BAK':>6}{'OVR':>6}  gaps(<-45dB)"]
    for r in R: L.append(f"{r['name']:<26}{r['dur']:>6}{r['rms']:>7}{r['peak']:>6}{r['floor']:>7}{r['snr']:>6}{r['clip']:>5}{str(r['f0']):>5}{str(r['sig']):>6}{str(r['bak']):>6}{str(r['ovr']):>6}  {r['gaps']}")
    sys.stdout.buffer.write(('\n'.join(L) + '\n').encode('utf-8'))
    json.dump(R, open(os.path.join(A.out, (A.tag or 'listen') + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

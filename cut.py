#!/usr/bin/env python3
"""長輩剪片小工具：剪停頓和廢話、配樂、大字幕、有動作的字卡。
  python cut.py check  任意 工作夾      → 檢查這台電腦跑不跑得動，自己做一支 4 秒影片試剪
  python cut.py listen 影片 工作夾      → sentences.txt（編號逐字稿）、words.json
  （看逐字稿，寫 工作夾/plan.json；沒寫就用自動版）
  python cut.py make   影片 工作夾      → out.mp4、cover.jpg、report.txt
影片只在這台電腦處理，不會上傳到任何地方。"""
import sys, os, re, json, subprocess, shutil, wave, difflib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
FPS, W, H = 30, 1080, 1920
K = 1.610                       # libass 照行高算字級，換算成真正的字寬
ALLW = []
GHOST = re.compile(r'字幕|Amara|訂閱.{0,6}(頻道|按讚|點贊)|请不吝|請不吝|明镜|明鏡|谢谢观看|謝謝觀看')   # 沒聲音時聽打模型會自己編的字
FILL = {'嗯', '呃', '欸', '嗯嗯', '呃呃'}

def ff():
    p = shutil.which('ffmpeg')
    if p and b' ass ' in subprocess.run([p, '-hide_banner', '-filters'], capture_output=True).stdout: return p
    import imageio_ffmpeg; return imageio_ffmpeg.get_ffmpeg_exe()

def run(a, **k):
    r = subprocess.run(a, capture_output=True, **k)
    if r.returncode: sys.exit('ffmpeg 失敗：\n' + r.stderr.decode('utf8', 'ignore')[-1800:])
    return r

def audio(src):
    raw = run([ff(), '-v', 'error', '-i', src, '-vn', '-ac', '1', '-ar', '16000', '-f', 's16le', '-']).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768

PUN = str.maketrans({'﹐': '，', ',': '，', '﹒': '。', '?': '？', '!': '！', '､': '、'})
def short(ws):
    """一句太長就沒辦法挑：在標點、停頓的地方切開，一段大約 6 秒內。"""
    if not ws: return []
    if ws[-1][2] - ws[0][1] <= 6 or len(ws) < 4: return [ws]
    def score(i):                                 # 在第 i 個字後面切
        gap = ws[i + 1][1] - ws[i][2]; n = ws[i + 1][0]
        s = min(gap, 1) * 3 + (2 if ws[i][0][-1] in '，。！？、' else 0) + (1 if n[:2] in ('然後', '所以', '但是', '因為', '那', '其實', '最近') else 0)
        mid = (ws[0][1] + ws[-1][2]) / 2; return s - abs(ws[i][2] - mid) / (ws[-1][2] - ws[0][1]) * 2
    ok = [i for i in range(1, len(ws) - 2)]
    i = max(ok, key=score) + 1; return short(ws[:i]) + short(ws[i:])

def by_sound(wav):
    """聽打模型裝不起來時的備援：只照聲音大小切段，字由 AI 助理自己聽、寫進 plan.json 的 fix。"""
    n = 320; lv = np.sqrt(np.mean(wav[:len(wav) // n * n].reshape(-1, n) ** 2, 1) + 1e-12)
    on = lv > max(np.percentile(lv, 15) * 2.2, np.percentile(lv, 95) * .06, .002); seg = []
    for i, x in enumerate(on):
        if not x: continue
        a, b = i * .02, (i + 1) * .02
        if seg and a - seg[-1][1] < .4 and b - seg[-1][0] <= 6: seg[-1][1] = b
        else: seg.append([a, b])
    return [{'n': k + 1, 'text': '□', 'words': [['□', round(a, 3), round(b, 3)]]} for k, (a, b) in enumerate(s for s in seg if s[1] - s[0] > .25)]

def listen(src, wd):
    try: out = by_text(src)
    except BaseException as e:
        if isinstance(e, KeyboardInterrupt): raise
        out = by_sound(audio(src)); print('聽打模型不能用（%s：%s）。改用備援：下面只有時間、沒有字。' % (type(e).__name__, str(e)[:120]))
        print('請你自己聽每一段，把整句話寫進 plan.json 的 fix。聽不到就不要寫，那一段不會有字幕。不要猜。')
    save(out, wd)

def by_text(src):
    os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '15'); os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '30')
    from faster_whisper import WhisperModel
    m = WhisperModel(os.environ.get('CUT_MODEL', 'small'), device='cpu', compute_type='int8')
    segs, _ = m.transcribe(audio(src), language='zh', word_timestamps=True, vad_filter=True, condition_on_previous_text=False,
                           initial_prompt='以下是台灣人用國語聊天，請用繁體中文。')
    out = []
    for s in segs:
        ws = [[w.word.strip().translate(PUN), round(float(w.start), 3), round(float(w.end), 3)] for w in s.words if w.word.strip()]
        if GHOST.search(''.join(w[0] for w in ws)): continue
        for p in short(ws): out.append({'n': len(out) + 1, 'text': ''.join(w[0] for w in p), 'words': p})
    if not out: raise RuntimeError('沒有聽到講話')
    return out

def save(out, wd):
    json.dump(out, open(os.path.join(wd, 'words.json'), 'w', encoding='utf8'), ensure_ascii=False)
    with open(os.path.join(wd, 'sentences.txt'), 'w', encoding='utf8') as f:
        for s in out: f.write('%d\t[%.1f–%.1f 秒]\t%s\n' % (s['n'], s['words'][0][1], s['words'][-1][2], s['text']))
    print(open(os.path.join(wd, 'sentences.txt'), encoding='utf8').read())

def chars(sent, fix):
    """每個字的時間。有改字就對齊原本的字，沒對到的平均補。"""
    cs = []
    for w, a, b in sent['words']:
        for i, c in enumerate(w): cs.append((c, a + (b - a) * i / len(w), a + (b - a) * (i + 1) / len(w)))
    if not fix: return cs
    old = ''.join(c[0] for c in cs); t = [None] * len(fix)
    for a, b, n in difflib.SequenceMatcher(None, old, fix, False).get_matching_blocks():
        for i in range(n): t[b + i] = cs[a + i][1:]
    s0, e0 = cs[0][1], cs[-1][2]; i = 0
    while i < len(t):
        if t[i]: i += 1; continue
        j = i
        while j < len(t) and not t[j]: j += 1
        a = t[i - 1][1] if i else s0; b = t[j][0] if j < len(t) else e0; b = max(b, a)
        for k in range(i, j): t[k] = (a + (b - a) * (k - i) / (j - i), a + (b - a) * (k - i + 1) / (j - i))
        i = j
    return [(c, *x) for c, x in zip(fix, t)]

def spans(sents, wav, gap):
    """要留的時間段：照字的時間，前後留一點，用音量把尾音留完整。"""
    n = 320; lv = np.sqrt(np.mean(wav[:len(wav) // n * n].reshape(-1, n) ** 2, 1) + 1e-12)
    th = max(np.percentile(lv, 15) * 2.2, np.percentile(lv, 95) * .06)
    loud = lambda t: lv[min(len(lv) - 1, max(0, int(t / .02)))] > th
    ws = [(a, b, s['n']) for s in sents for w, a, b in s['words'] if w.strip('，。！？、 ') not in FILL]
    allw = ALLW
    out = []
    for a, b, _ in ws:
        prev = max([y for x, y in allw if y <= a + .001] or [0]); nxt = min([x for x, y in allw if x >= b - .001] or [len(wav) / 16000])
        lo, hi = max(prev, a - .10), min(nxt, b + .10)
        while hi < min(nxt, b + .32) and loud(hi): hi += .02
        if out and lo - out[-1][1] < gap: out[-1][1] = max(out[-1][1], hi)
        else: out.append([lo, hi])
    fin = []
    for a, b in out:
        t, q, st = a, None, a
        while t < b:
            if loud(t):
                if q is not None and t - q > .36: fin.append([st, q + .12]); st = t - .10
                q = None
            elif q is None: q = t
            t += .02
        fin.append([st, min(b, q + .16) if q is not None else b])
    out = [x for x in fin if x[1] - x[0] > .12]
    return [[round(a * FPS) / FPS, max(round(a * FPS) + 3, round(b * FPS)) / FPS] for a, b in out]

def music(path, sec, mood):
    """自己合成的配樂，沒有版權問題。"""
    bpm, chords, wave_ = {'warm': (84, [[48, 55, 64, 67], [45, 52, 60, 64], [41, 48, 57, 60], [43, 50, 59, 62]], 1.0),
        'happy': (108, [[48, 55, 64, 67], [43, 50, 59, 67], [45, 52, 60, 69], [41, 48, 57, 65]], 1.5),
        'calm': (66, [[41, 48, 57, 64], [48, 55, 64, 71], [45, 52, 60, 67], [43, 50, 59, 62]], .7)}[mood]
    sr = 44100; N = int((sec + 2) * sr); x = np.zeros(N + sr * 4, np.float32); beat = 60 / bpm; step = beat / 2; i = 0; rng = np.random.RandomState(7)
    def note(m, t, d, v, pad=False):
        f = 440 * 2 ** ((m - 69) / 12); n = int(d * sr); tt = np.arange(n) / sr; s = int(t * sr)
        if pad: y = np.sin(2 * np.pi * f * tt) * np.minimum(1, tt / .6) * np.minimum(1, (d - tt) / .8)
        else: y = (np.sin(2 * np.pi * f * tt) + .35 * np.sin(4 * np.pi * f * tt) * np.exp(-tt * 5) + .12 * np.sin(6 * np.pi * f * tt) * np.exp(-tt * 9)) * np.exp(-tt * 2.6) * np.minimum(1, tt / .006)
        e = min(len(x), s + n)
        if e > s: x[s:e] += (y[:e - s] * v).astype(np.float32)
    pat = [0, 2, 3, 2, 1, 2, 3, 2]
    while i * step < sec + 1:
        c = chords[(i // 8) % 4]; t = i * step
        if i % 8 == 0:
            note(c[0] - 12 if c[0] > 43 else c[0], t, 8 * step, .30); [note(m, t, 8 * step + .5, .045, True) for m in c[1:]]
        if wave_ > .8 or i % 2 == 0: note(c[pat[i % 8]] + 12, t + rng.uniform(0, .012), 1.6, .16 * wave_ ** .3)
        if mood == 'happy' and i % 4 == 2: note(c[3] + 24, t, .5, .07)
        i += 1
    x = x[:N]; x *= .5 / (np.abs(x).max() + 1e-9)
    with wave.open(path, 'wb') as f: f.setnchannels(1); f.setsampwidth(2); f.setframerate(sr); f.writeframes((x * 32767).astype(np.int16).tobytes())

# ---------- 字幕和字卡 ----------
def ts(t): t = max(0, t); return '%d:%02d:%05.2f' % (t // 3600, t % 3600 // 60, t % 60)
def width(s, fs): return sum(fs if ord(c) > 255 else fs * .58 for c in s)
def esc(s): return s.replace('\\', '').replace('{', '（').replace('}', '）').replace('\n', ' ')
def rr(w, h, r):
    k = r * .45
    return f'm {r:.0f} 0 l {w-r:.0f} 0 b {w-k:.0f} 0 {w} {k:.0f} {w} {r:.0f} l {w} {h-r:.0f} b {w} {h-k:.0f} {w-k:.0f} {h} {w-r:.0f} {h} l {r:.0f} {h} b {k:.0f} {h} 0 {h-k:.0f} 0 {h-r:.0f} l 0 {r:.0f} b 0 {k:.0f} {k:.0f} 0 {r:.0f} 0'
RED, YEL, INK, WHT = '&H2A3BE8&', '&H2FD4FF&', '&H1A1414&', '&HFFFFFF&'
def toks(s):
    """斷詞，字幕不要把一個詞拆成兩行。"""
    try:
        import jieba, logging; jieba.setLogLevel(logging.ERROR); return [t for t in jieba.cut(s) if t]
    except ImportError: return re.findall(r'[A-Za-z0-9 .%+-]+|.', s)
def chunks(s, mx):
    """切成幾行，每行差不多長，回傳切點（字的位置）。"""
    n = int(np.ceil(width(s, 1) / mx)); cut, p = [], 0
    if n < 2: return []
    ends = [];
    for t in toks(s): p += len(t); ends.append(p)
    goal = width(s, 1) / n; last = 0
    for k in range(1, n):
        def cost(e):
            c = abs(width(s[:e], 1) - goal * k)
            if s[e:e + 1] in '的了嗎呢吧啊們得過著個些': c += 3
            if s[e:e + 2] in ('因為', '所以', '但是', '只是', '或是', '然後', '還有', '他們', '她們'): c -= 2
            if s[e - 1:e] in '我你他她這那很不一': c += 1.2
            if s[e - 1:e] == s[e:e + 1]: c += 6      # 媽媽、慢慢 不拆開
            if e not in ends: c += 2
            return c
        c = [e for e in range(last + 1, len(s)) if e in ends or s[e - 1] == s[e] or s[e - 2:e - 1] == s[e - 1]]
        if c: last = min(c, key=cost); cut.append(last)
    return cut
def split2(s, mx):
    if '|' in s: return [x.strip() for x in s.split('|')][:2]
    if width(s, 1) <= mx: return [s]
    c = chunks(s, max(mx, width(s, 1) / 2 + .1)); c = c[0] if c else (len(s) + 1) // 2
    return [s[:c].strip('，、 '), s[c:].strip()]

def card(ev, a, b, text, style):
    text = esc(text); L = split2(text, 7.5); fs = min(128 if style == 'title' else 112, 820 / max(width(l, 1) for l in L)); y0 = 1130 - (len(L) - 1) * fs * .62
    for i, l in enumerate(L):
        y = y0 + i * fs * 1.24; w = width(l, fs); x = 540 - w / 2
        if style == 'title':                      # 一個字一個字跳出來
            for k, c in enumerate(l):
                cw = width(c, fs); t = a + .05 * (k + (len(L[0]) if i else 0))
                ev.append((3, t, b, r'{\an5\pos(%.0f,%.0f)\fs%.0f\bord9\shad5\1c%s\3c%s\fscx0\fscy0\t(0,130,\fscx125\fscy125)\t(130,230,\fscx100\fscy100)\fad(0,150)}%s' % (x + cw / 2, y, fs * K, YEL if i == len(L) - 1 else WHT, INK, c))); x += cw
        else:
            pw, ph = w + 76, fs * 1.36; box, ink = (RED, WHT) if style == 'pop' else (YEL, INK); t = a + .09 * i
            bx, by = 540 - pw / 2, y - ph / 2 + 4
            if style == 'pop': mv = lambda px, py: r'\move(%.0f,%.0f,%.0f,%.0f,0,170)\frz%s\t(0,170,\frz0)' % (px, py + 150, px, py, 5 - 10 * (i % 2)); tm = mv
            else: mv = lambda px, py: r'\pos(%.0f,%.0f)\clip(0,0,%.0f,1920)\t(0,260,\clip(0,0,%.0f,1920))' % (px, py, bx, bx + pw + 10); tm = mv
            ev.append((2, t, b, r'{\an7%s\bord0\shad6\4a&H90&\1c%s\fad(60,150)\p1}%s' % (mv(bx, by), box, rr(round(pw), round(ph), 30))))
            ev.append((3, t, b, r'{\an5%s\fs%.0f\bord0\shad0\1c%s\fad(60,150)}%s' % (tm(540, y), fs * K, ink, l)))
    if style != 'mark':                           # 旁邊放射的小線
        for k, (dx, r) in enumerate([(-430, 35), (-450, 0), (-430, -35), (430, -35), (450, 0), (430, 35)]):
            ev.append((2, a + .16, min(b, a + .75), r'{\an5\move(%d,%d,%d,%d,0,220)\frz%d\bord0\shad0\1c%s\fad(40,260)\p1}m 0 0 l 62 0 62 13 0 13' % (540 + dx * .86, y0 + r * 2.0, 540 + dx, y0 + r * 2.7, -r if dx < 0 else r * -1 + 0, YEL)))

def make(src, wd):
    global SENT
    SENT = json.load(open(os.path.join(wd, 'words.json'), encoding='utf8')); pf = os.path.join(wd, 'plan.json')
    ALLW[:] = sorted((a, b) for s in SENT for w, a, b in s['words'])
    P = json.load(open(pf, encoding='utf8')) if os.path.exists(pf) else {}
    ids = {s['n'] for s in SENT}; keep = P.get('keep') or sorted(ids); bad = [k for k in keep if k not in ids]
    if bad: sys.exit('plan.json 的 keep 有不存在的編號：%s' % bad)
    order = [s for s in SENT if s['n'] in set(keep)]; fix = {int(k): v for k, v in (P.get('fix') or {}).items()}
    for c in P.get('cut', []):                    # 只剪掉一句裡的幾個字
        for s in order:
            if s['n'] != c.get('n'): continue
            j = ''.join(w[0] for w in s['words']); p = j.rfind(c['text']) if c.get('last') else j.find(c['text'])
            if p < 0: sys.exit('第 %d 句找不到「%s」' % (c['n'], c['text']))
            q, k, left = p + len(c['text']), 0, []
            for w in s['words']:
                if k + len(w[0]) <= p or k >= q: left.append(w)
                k += len(w[0])
            s['words'] = left
    order = [s for s in order if s['words']]
    wav = audio(src); sp = spans(order, wav, float(P.get('gap', .30))); total = sum(b - a for a, b in sp)
    def nt(t):                                    # 原片時間 → 成片時間
        acc = 0
        for a, b in sp:
            if t < a: return acc
            if t <= b: return acc + t - a
            acc += b - a
        return acc
    ev, first = [], {}; hot = [h for h in P.get('hot', []) if h]
    lines = []
    if not order: sys.exit('沒有可以留的聲音，這支不能剪。')
    for s in order:
        if s['text'] == '□' and not fix.get(s['n']):
            first[s['n']] = (nt(s['words'][0][1]), nt(s['words'][-1][2])); continue
        cs = [(c, nt(a), nt(b)) for c, a, b in chars(s, fix.get(s['n'])) ]; first[s['n']] = (cs[0][1], cs[-1][2]); cur = []
        for c in cs + [('。', 0, 0)]:
            if c[0] in '，。！？、,!?﹐':
                while cur and not cur[0][0].strip(): cur.pop(0)
                if cur:
                    p = [0] + chunks(''.join(x[0] for x in cur), 9.6) + [len(cur)]
                    lines += [cur[a:b] for a, b in zip(p, p[1:]) if ''.join(x[0] for x in cur[a:b]).strip()]
                cur = []
            else: cur.append(c)
    for i, l in enumerate(lines):
        txt = esc(''.join(c[0] for c in l).strip()); a = l[0][1]; b = min(l[-1][2] + .35, lines[i + 1][0][1] if i + 1 < len(lines) else total)
        if b - a < .12: b = a + .12
        fs = min(96, 860 / max(1, width(txt, 1)))
        for h in hot: txt = txt.replace(esc(h), r'{\1c%s}%s{\1c%s}' % (YEL, esc(h), WHT))
        ev.append((1, a, b, r'{\an5\pos(540,1395)\fs%.0f\bord8\shad3\1c%s\3c%s\fscx92\fscy92\t(0,90,\fscx100\fscy100)}%s' % (fs * K, WHT, INK, txt)))
    if P.get('title'): card(ev, .1, min(3.0, total), P['title'], 'title')
    cards = []
    for c in P.get('cards', []):
        if c.get('at') in first:
            a, b = first[c['at']]; cards.append([max(a, 3.1 if P.get('title') else 0), max(b, a + 1.5), c])
    cards.sort(key=lambda x: x[0])
    for i, (a, b, c) in enumerate(cards):
        b = min(b, a + 3.2, cards[i + 1][0] - .05 if i + 1 < len(cards) else total)
        if b - a > .7: card(ev, a, b, c['text'], c.get('style', 'pop'))
    if P.get('end'): card(ev, max(0, total - .3), total + 2.2, P['end'], 'mark')
    dur = total + (2.2 if P.get('end') else .3)
    shutil.copy(os.path.join(HERE, 'font.ttf'), os.path.join(wd, 'font.ttf'))
    with open(os.path.join(wd, 'sub.ass'), 'w', encoding='utf8') as f:
        f.write('[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 2\nYCbCr Matrix: TV.709\n[V4+ Styles]\nFormat: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\nStyle: D,LINE Seed TW_TTF ExtraBold,90,&H00FFFFFF,&H00FFFFFF,&H00141414,&H80000000,0,0,0,0,100,100,0,0,1,8,3,5,40,40,40,1\n[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n')
        for l, a, b, t in sorted(ev, key=lambda e: e[1]): f.write('Dialogue: %d,%s,%s,D,,0,0,0,,%s\n' % (l, ts(a), ts(b), t))
    mood = P.get('mood', 'warm'); mood = mood if mood in ('warm', 'happy', 'calm') else 'warm'; music(os.path.join(wd, 'bgm.wav'), dur, mood)
    src = os.path.abspath(src); info = subprocess.run([ff(), '-hide_banner', '-i', src], capture_output=True).stderr.decode('utf8', 'ignore')
    head = run([ff(), '-v', 'error', '-i', src, '-frames:v', '1', '-f', 'image2pipe', '-c:v', 'ppm', '-']).stdout[:20].split(); vw, vh = int(head[1]), int(head[2])
    tone = 'zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,' if re.search(r'arib-std-b67|smpte2084', info) else ''
    sel = '+'.join('between(n,%d,%d)' % (round(a * FPS), round(b * FPS) - 1) for a, b in sp)
    fit = f'scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H}' if vh > vw else f'split[p][q];[p]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=40,eq=brightness=-.15[bg];[q]scale={W}:-2:flags=lanczos[fg];[bg][fg]overlay=0:(H-h)/2-160'
    zo = '+'.join('between(n,%d,%d)' % (round(nt(a) * FPS + (i > 0)), round(nt(b) * FPS)) for i, (a, b) in enumerate(sp) if i % 2) or '0'
    fit += f",scale=w='if({zo},1150,1080)':h=-2:eval=frame:flags=bicubic,crop={W}:{H}:(iw-{W})/2:(ih-{H})*.3"
    ab = ';'.join('[a%d]atrim=%.4f:%.4f,asetpts=PTS-STARTPTS,afade=t=in:d=0.012,afade=t=out:st=%.4f:d=0.012[s%d]' % (i, a, b, max(0, b - a - .012), i) for i, (a, b) in enumerate(sp)); n = len(sp)
    g = (f"[0:v]fps={FPS}:start_time=0,select='{sel}',setpts=N/{FPS}/TB,fps={FPS},{tone}{fit},setsar=1,tpad=stop_mode=clone:stop_duration={dur-total:.3f},ass=sub.ass:fontsdir=.,format=yuv420p[v];"
         f"[0:a]aformat=sample_rates=48000:channel_layouts=mono,highpass=f=80,afftdn=nr=8,asplit={n}" + ''.join('[a%d]' % i for i in range(n)) + ';' + ab + ';' + ''.join('[s%d]' % i for i in range(n)) + f'concat=n={n}:v=0:a=1,loudnorm=I=-15:TP=-2:LRA=8,aresample=48000,apad=whole_dur={dur:.3f},asplit[vo][key];'
         f"[1:a]aresample=48000,volume={float(P.get('music', .30))},afade=t=out:st={max(0,dur-1.5):.2f}:d=1.5[m0];[m0][key]sidechaincompress=threshold=.03:ratio=5:attack=15:release=350[m];[vo][m]amix=inputs=2:duration=first:normalize=0,volume=2.8dB,alimiter=limit=0.82:level=0[a]")
    open(os.path.join(wd, 'graph.txt'), 'w').write(g)
    run([ff(), '-y', '-v', 'error', '-i', src, '-i', 'bgm.wav', '-/filter_complex', 'graph.txt', '-map', '[v]', '-map', '[a]', '-t', '%.3f' % dur, '-r', str(FPS), '-fps_mode', 'cfr', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-maxrate', '6M', '-bufsize', '12M',
         '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-c:a', 'aac', '-b:a', '160k', '-ac', '2', '-movflags', '+faststart', 'out.mp4'], cwd=wd)
    run([ff(), '-y', '-v', 'error', '-ss', '1.6', '-i', 'out.mp4', '-frames:v', '1', '-q:v', '2', 'cover.jpg'], cwd=wd)
    rep = '原片 %.0f 秒 → 成片 %.0f 秒，剪了 %d 刀，字卡 %d 張。\n剪掉的句子：\n' % (len(wav) / 16000, dur, n - 1, len(cards)) + '\n'.join('%d %s' % (s['n'], s['text']) for s in SENT if s['n'] not in keep)
    if P.get('cut'): rep += '\n只剪掉幾個字的：\n' + '\n'.join('%s %s' % (c['n'], c['text']) for c in P['cut'])
    open(os.path.join(wd, 'report.txt'), 'w', encoding='utf8').write(rep); print(rep)

def check(_, wd):
    """印出每一項好不好，最後自己做一支影片試剪。有 ✗ 就照 AGENT.md 的備援做，不要硬跑。"""
    os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '15'); os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '30')
    import platform, time, importlib.util as iu, urllib.request as ur
    say = lambda ok, a, b='': print(('✓ ' if ok else '✗ ') + a + ('：' + str(b) if b != '' else ''), flush=True)
    say(sys.version_info >= (3, 9), 'Python', platform.python_version() + ' ' + platform.system() + ' ' + platform.machine())
    try: mem = '%.1f GB' % (os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30)
    except Exception: mem = '看不到'
    say(True, '處理器／記憶體／剩餘空間', '%s 顆／%s／%.1f GB' % (os.cpu_count(), mem, shutil.disk_usage(wd).free / 2**30))
    for n, u in (('GitHub', 'https://github.com'), ('套件網站', 'https://pypi.org/simple/numpy/'), ('聽打模型網站', 'https://huggingface.co')):
        try: say(ur.urlopen(ur.Request(u, headers={'User-Agent': 'python'}), timeout=12).status == 200, '連得到' + n)
        except Exception as e: say(False, '連得到' + n, type(e).__name__)
    say(bool(iu.find_spec('faster_whisper')), '聽打套件'); say(bool(iu.find_spec('jieba')), '斷詞套件')
    try:
        from faster_whisper import WhisperModel; WhisperModel(os.environ.get('CUT_MODEL', 'small'), device='cpu', compute_type='int8'); say(True, '聽打模型')
    except BaseException as e: say(False, '聽打模型（會改用備援）', type(e).__name__)
    say(b' ass ' in subprocess.run([ff(), '-hide_banner', '-filters'], capture_output=True).stdout, 'ffmpeg 能上字幕')
    t0 = time.time(); src = os.path.join(wd, 'test.mp4')
    run([ff(), '-y', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=0x2f6f8f:s=720x1280:r=30:d=6', '-f', 'lavfi', '-i', "aevalsrc='0.3*sin(2*PI*220*t)*(lt(t,2)+gt(t,4))':s=44100:d=6", '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', src])
    save(by_sound(audio(src)), wd)
    json.dump({'title': '剪片|測試成功', 'fix': {'1': '第一段，中間停了兩秒。', '2': '停頓剪掉了。'}}, open(os.path.join(wd, 'plan.json'), 'w', encoding='utf8'), ensure_ascii=False)
    make(src, wd); say(os.path.getsize(os.path.join(wd, 'out.mp4')) > 9999, '試剪成功：' + os.path.join(wd, 'out.mp4'), '%.0f 秒做完' % (time.time() - t0))
    for f in ('plan.json', 'words.json', 'sentences.txt'): os.remove(os.path.join(wd, f))

if __name__ == '__main__':
    if len(sys.argv) < 4 or sys.argv[1] not in ('check', 'listen', 'make'): sys.exit(__doc__)
    os.makedirs(sys.argv[3], exist_ok=True); globals()[sys.argv[1]](sys.argv[2], sys.argv[3])

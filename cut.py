#!/usr/bin/env python3
"""長輩剪片小工具 2：照腳本重排、人像探出畫框、字不壓臉、配樂、封面。
  python cut.py check  x    工作夾   → 檢查這台電腦，自己做一支小影片試剪
  python cut.py listen 影片 工作夾   → 逐字稿 sentences.txt、臉部縮圖 faces.jpg
  （讀 AGENT.md，寫 工作夾/plan.json）
  python cut.py plan   影片 工作夾   → 只檢查腳本，印出成片的完整講稿，不算圖
  python cut.py make   影片 工作夾   → out.mp4、cover.jpg、check.jpg、report.txt
影片只在這台電腦處理，不會上傳。"""
import sys, os, re, json, subprocess, shutil, wave, difflib, math, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
FPS, W, H, SR = 30, 1080, 1920, 48000
FILL = {'嗯', '呃', '欸', '嗯嗯', '呃呃', '啊'}
GHOST = re.compile(r'字幕|Amara|訂閱.{0,6}(頻道|按讚|點贊)|请不吝|請不吝|明镜|明鏡|谢谢观看|謝謝觀看')
VID = re.compile(r'\.(mp4|mov|m4v|webm)$', re.I)
THEME = {'sun': ((255, 205, 74), (255, 170, 60), (30, 24, 20), (226, 60, 44)), 'leaf': ((188, 224, 150), (96, 178, 120), (18, 38, 28), (232, 88, 48)),
         'rose': ((255, 206, 200), (246, 150, 150), (52, 20, 28), (196, 34, 70)), 'sky': ((170, 220, 250), (92, 164, 232), (14, 30, 54), (240, 92, 40))}

def ff():
    p = shutil.which('ffmpeg')
    if p and b'libx264' in subprocess.run([p, '-hide_banner', '-encoders'], capture_output=True).stdout: return p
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
    save(out, wd); faces(src, wd)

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

def width(s, fs): return sum(fs if ord(c) > 255 else fs * .58 for c in s)
T2S = {}
def toks0(s):
    """斷詞，字幕不要把一個詞拆成兩行。"""
    try:
        import jieba, logging; jieba.setLogLevel(logging.ERROR); q = s
        try:
            from opencc import OpenCC; q = ''.join((lambda z: z if len(z) == 1 else c)(T2S.setdefault(c, OpenCC('t2s').convert(c)) if c not in T2S else T2S[c]) for c in s)   # 先轉簡體斷詞比較準
        except ImportError: pass
        out, p = [], 0
        for t in jieba.cut(q): out.append(s[p:p + len(t)]); p += len(t)
        return out
    except ImportError: return re.findall(r'[A-Za-z0-9 .%+-]+|.', s)
def toks(s):
    """斷詞後再黏一次：一分＋鐘、連動＋之後、忙＋嘛 都不可以拆到兩行。"""
    out = []
    for x in toks0(s):
        p = out[-1] if out else ''
        if p and x.strip() and (re.match(r'^[鐘鍾嘛啊呢吧喔啦耶了的嗎們著過]+$', x) or re.search(r'[一二三四五六七八九十百千萬兩幾半\d]$', p) and re.match(r'^[分秒點天年月日週次個支位塊元歲件家句條集段種些樣][鐘]?$', x) or p[-1] in '之以' and x[0] in '後前上下') : out[-1] += x
        else: out.append(x)
    return out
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
            if s[max(0, e - 2):e] in ('什麼', '個人', '這個', '那個', '一個', '一種', '這些', '那些', '我們', '他們', '她們'): c += 3
            if s[e:e + 2] in ('一下', '一些', '起來', '出來', '過來', '下來', '之後', '以後', '時候'): c += 3
            if s[e - 1:e] in '我你他她這那很不一': c += 3
            if s[e - 1:e] == s[e:e + 1]: c += 6      # 媽媽、慢慢 不拆開
            if s[e - 1:e] in '在把被跟和要會': c += 3
            if e - last < 3 or len(s) - e < 3: c += 4
            if e not in ends: c += 2
            return c
        c = [e for e in range(last + 1, len(s)) if e in ends or s[e - 1] == s[e] or s[e - 2:e - 1] == s[e - 1]]
        if c: last = min(c, key=cost); cut.append(last)
    return cut

# ---------- 臉、人像 ----------
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
cv2.setNumThreads(max(1, os.cpu_count() or 1))
class Eye:
    def __init__(s):
        s.f = cv2.FaceDetectorYN.create(os.path.join(HERE, 'models/face.onnx'), '', (270, 480), .55)
        s.net = cv2.dnn.readNetFromONNX(os.path.join(HERE, 'models/seg.onnx')); s.prev = None
    def face(s, img):
        """回傳最大的臉 (x, y, w, h, 有沒有正面)，座標是 1080×1920。沒有臉就 None。"""
        r = s.f.detect(cv2.resize(img, (270, 480), interpolation=cv2.INTER_AREA))[1]
        if r is None: return None
        b = max(r, key=lambda z: z[2] * z[3]); k = 4.0; eyes = abs(b[4] - b[6]) / max(1, b[2]); nose = abs((b[4] + b[6]) / 2 - b[8]) / max(1, b[2])
        return b[0] * k, b[1] * k, b[2] * k, b[3] * k, float(eyes - nose * 1.5)
    def mask(s, img, smooth=True):
        """人像遮罩 540×960，0–1。前後格混一點，邊緣才不會閃。"""
        f = cv2.resize(img, (540, 960), interpolation=cv2.INTER_AREA)
        s.net.setInput(cv2.dnn.blobFromImage(f, 1 / 127.5, (192, 192), (127.5,) * 3, swapRB=True)); o = s.net.forward()[0]
        m = o[1] if 0 <= o.min() and o.max() <= 1.001 else 1 / (1 + np.exp(o[0] - o[1])); m = m.astype(np.float32)
        c, lab, st, _ = cv2.connectedComponentsWithStats((m > .45).astype(np.uint8))                     # 只留最大那塊＝人，背景的帽子、玩偶不要
        if c > 2: keep = cv2.dilate((lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8), np.ones((5, 5), np.uint8)); m = m * keep
        if smooth and s.prev is not None and np.abs(s.prev - m).mean() < .06: m = .6 * m + .4 * s.prev
        s.prev = m if smooth else s.prev
        p = cv2.resize(m, (540, 960), interpolation=cv2.INTER_CUBIC); g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        b = lambda x: cv2.blur(x, (13, 13)); mi, mp = b(g), b(p); a = (b(g * p) - mi * mp) / (b(g * g) - mi * mi + 1e-4)
        return np.clip((b(a) * g + b(mp - a * mi) - .3) / .45, 0, 1)

# ---------- 讀原片 ----------
def probe(src):
    i = subprocess.run([ff(), '-hide_banner', '-i', src], capture_output=True).stderr.decode('utf8', 'ignore')
    if b' zscale ' not in subprocess.run([ff(), '-hide_banner', '-filters'], capture_output=True).stdout: return ''
    return 'zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,' if re.search(r'arib-std-b67|smpte2084', i) else ''
def frames(src, a, n, tone):
    vf = f'fps={FPS},{tone}scale={W}:{H}:force_original_aspect_ratio=increase:flags=bicubic,crop={W}:{H},format=bgr24'
    p = subprocess.Popen([ff(), '-v', 'error', '-ss', '%.4f' % max(0, a), '-i', src, '-an', '-vf', vf, '-frames:v', str(n), '-f', 'rawvideo', '-'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    last = None
    for _ in range(n):
        b = p.stdout.read(W * H * 3)
        if len(b) < W * H * 3: break
        last = np.frombuffer(b, np.uint8).reshape(H, W, 3); yield last
    else: p.stdout.close(); p.wait(); return
    p.wait()

# ---------- 腳本 ----------
PU = '，。！？、,.!? 　'
def plain(s): return ''.join(c for c in s if c not in PU).lower()
def resolve(P, SENT):
    """plan.json → 每一場、每一刀的字和時間。順序照 plan，不照原片。"""
    by = {s['n']: s for s in SENT}; scenes = []; err = []
    for si, sc in enumerate(P.get('scenes', [])):
        cl = []
        for c in sc.get('clips', []):
            c = {'n': c} if isinstance(c, (int, list)) else dict(c); ns = c['n'] if isinstance(c['n'], list) else [c['n']]
            if any(n not in by for n in ns): err.append('第 %d 場：沒有編號 %s' % (si + 1, ns)); continue
            words = [w for n in ns for w in by[n]['words']]; cs = chars({'words': words}, None)
            if c.get('text'):
                idx = [i for i, x in enumerate(cs) if x[0] not in PU]; flat = ''.join(cs[i][0] for i in idx).lower(); q = plain(c['text']); p = flat.find(q)
                if p < 0 or not q: err.append('第 %d 場：第 %s 句裡找不到「%s」' % (si + 1, ns, c['text'])); continue
                a, b = cs[idx[p]][1], cs[idx[p + len(q) - 1]][2]
                words = [[x[0], x[1], x[2]] for x in cs[idx[p]:idx[p + len(q) - 1] + 1]]
            if c.get('sub'): cs = chars({'words': words}, c['sub'])
            else: cs = chars({'words': words}, None)
            if ''.join(w[0] for w in words).strip('□') == '' and not c.get('sub'): cs = []
            cl.append({'n': ns, 'own': bool(c.get('sub')), 'words': words, 'cs': cs, 'at': [(it['t'] if isinstance(it, dict) else it) for it in c.get('items', [])]})
        if cl: scenes.append({**sc, 'cl': cl})
        elif not err: err.append('第 %d 場沒有 clips' % (si + 1))
    return scenes, err

def cutup(words, wav, allw):
    """一刀裡面再把停頓、嗯啊剪掉。回傳 [[a,b],...]，對齊影格。"""
    n = 320; lv = np.sqrt(np.mean(wav[:len(wav) // n * n].reshape(-1, n) ** 2, 1) + 1e-12); th = max(np.percentile(lv, 15) * 2.0, np.percentile(lv, 95) * .05)
    loud = lambda t: lv[min(len(lv) - 1, max(0, int(t / .02)))] > th; out = []
    ws = [(a, b) for w, a, b in words if w.strip(PU) not in FILL] or [(a, b) for w, a, b in words]
    for i, (a, b) in enumerate(ws):
        prev = max([y for x, y in allw if y <= a + .001] or [0]); nxt = min([x for x, y in allw if x >= b - .001] or [len(wav) / 16000])
        lo, hi = max(prev, a - .10), min(nxt, b + .12)
        if not out and prev and a - prev < .05: lo = a + .06          # 從句子中間切進來，前一個字的尾音不要
        while hi < min(nxt, b + .35) and loud(hi): hi += .02
        if out and lo - out[-1][1] < .34: out[-1][1] = max(out[-1][1], hi)
        else: out.append([lo, hi])
    fin = []
    for a, b in out:
        while a < b - .2 and not loud(a) and not loud(a + .06): a += .02          # 開頭沒聲音的去掉
        t, q, st = a, None, a
        while t < b:
            if loud(t):
                if q is not None and t - q > .42: fin.append([st, q + .14]); st = t - .10
                q = None
            elif q is None: q = t
            t += .02
        fin.append([st, min(b, q + .20) if q is not None else b])
    return [[round(a * FPS) / FPS, max(round(a * FPS) + 4, round(b * FPS)) / FPS] for a, b in fin if b - a > .14]

# ---------- 畫圖 ----------
FONT = {}
def font(z):
    if z not in FONT: FONT[z] = ImageFont.truetype(os.path.join(HERE, 'font.ttf'), z)
    return FONT[z]
def tw(s, z): return font(z).getlength(s)
def fit(s, mx, z):
    while z > 30 and tw(s, z) > mx: z -= 2
    return z
def pre(im):
    a = np.asarray(im).astype(np.float32); al = a[..., 3:] / 255; return np.dstack([a[..., 2::-1] * al, al])       # BGR 乘好透明度
def text(s, z, col, stroke=0, scol=(0, 0, 0), box=None, pad=(34, 16), rot=0, hot=(), hc=((255, 212, 47), (26, 20, 20)), shadow=True, rad=26):
    """一行字變成一張小圖。hot 的字加底色。"""
    m = stroke + 26; tl = tw(s, z); w = int(tl + (pad[0] * 2 if box else 0)) + m * 2; h = int(z * 1.18 + (pad[1] * 2 if box else 0)) + m * 2
    im = Image.new('RGBA', (w, h)); d = ImageDraw.Draw(im); x0 = m + (pad[0] if box else 0); cy = h / 2
    if box: d.rounded_rectangle((m, m, w - m, h - m), rad, fill=box + (255,))
    if stroke: d.text((x0, cy), s, font=font(z), fill=scol + (255,), anchor='lm', stroke_width=stroke, stroke_fill=scol + (255,))
    d.text((x0, cy), s, font=font(z), fill=col + (255,), anchor='lm')
    for q in hot:
        i = s.find(q)
        if q and i >= 0:
            a = x0 + tw(s[:i], z); b = a + tw(q, z); d.rounded_rectangle((a - 8, cy - z * .62, b + 8, cy + z * .62), 16, fill=hc[0] + (255,)); d.text((a, cy), q, font=font(z), fill=hc[1] + (255,), anchor='lm')
    if rot: im = im.rotate(rot, expand=True, resample=Image.BICUBIC)
    if shadow:
        sh = Image.new('RGBA', im.size); sh.putalpha(im.getchannel('A').filter(ImageFilter.GaussianBlur(9)).point(lambda v: int(v * .34))); o = Image.new('RGBA', im.size); o.alpha_composite(sh, (0, 8)) ; o.alpha_composite(im); im = o
    return pre(im)
def blit(cv, sp, cx, cy, k=1.0, al=1.0):
    if k <= .02 or al <= .01: return
    if abs(k - 1) > .004: sp = cv2.resize(sp, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)
    h, w = sp.shape[:2]; x, y = int(round(cx - w / 2)), int(round(cy - h / 2)); a, b, c, d = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if c <= a or d <= b: return
    q = sp[b - y:d - y, a - x:c - x]; r = cv[b:d, a:c]; r[:] = np.clip(r * (1 - q[..., 3:] * al) + q[..., :3] * al, 0, 255).astype(np.uint8)
def split2(s, mx=6.5):
    if '|' in s: return [x.strip() for x in s.split('|') if x.strip()][:2]
    if width(s, 1) <= mx: return [s]
    c = chunks(s, max(mx, width(s, 1) / 2 + .1)); c = c[0] if c else (len(s) + 1) // 2; return [s[:c].strip('，、 '), s[c:].strip()]
def head_sp(s, T, big=168, mx=930):
    """標題：第一行深色大字，第二行彩色底白字。"""
    L = split2(s); out = []
    for i, l in enumerate(L):
        last = i == len(L) - 1; z = fit(l, mx - (90 if last else 0), big if width(l, 1) <= 6 else int(big * .9))
        out.append((text(l, z, (255, 255, 255), box=T[3], pad=(36, 12), rot=1.6) if last else text(l, z, T[2], 14, (255, 255, 255))))
    return out
def cover_fit(p):
    im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if im is None: return None
    k = max(W / im.shape[1], H / im.shape[0]); im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC); y, x = (im.shape[0] - H) // 2, (im.shape[1] - W) // 2; return im[y:y + H, x:x + W].copy()
def paper(T):
    """背景：漸層＋大圓＋小點，不用另外的圖。"""
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]; g = np.array(T[0], np.float32) * (1 - y) + np.array(T[1], np.float32) * y; im = Image.fromarray(np.repeat(g, W, 1).astype(np.uint8)).convert('RGBA')
    o = Image.new('RGBA', (W, H)); d = ImageDraw.Draw(o)
    for x, yy, r, a in ((930, 150, 330, 70), (60, 640, 260, 46), (1010, 1500, 380, 40), (120, 1800, 300, 50)): d.ellipse((x - r, yy - r, x + r, yy + r), fill=(255, 255, 255, a))
    for i in range(9):
        for j in range(7): d.ellipse((40 + i * 34, 40 + j * 34, 50 + i * 34, 50 + j * 34), fill=T[2] + (34,))
    im.alpha_composite(o); return np.asarray(im.convert('RGB'))[..., ::-1].copy()
ease = lambda t: 1 - (1 - min(1, max(0, t))) ** 3
def bounce(t):                                      # 0→1，稍微超過再回來
    t = min(1, max(0, t)); c = 1.9; return 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2

def layout(look, F):
    """一場的版面。F = 臉中心x、額頭y、下巴y、頭髮頂y（原片座標）。回傳畫框、放大、位移、字的位置。"""
    fx, fy, chin, top = F; fh = max(180, chin - fy)
    if look == 'stage':
        pop = top > 40; s = max(.95, min(1.15, 520 / fh)); up = 680 if pop else 740
        if pop: s = max(.68, min(s, 740 / max(300, chin - top)))        # 臉太近就縮小，留位置給標題
        else: s = max(.8, min(s, 690 / max(300, chin)))
        ty = up - s * top if pop else up
        if ty + s * chin > 1400: ty = 1400 - s * chin
        w = min(960, s * W); y0 = ty + s * top + 120 if pop else ty; x0 = 540 - w / 2; x1 = 540 + w / 2; tx = min(x0, max(x1 - s * W, 540 - s * fx)); y0 = max(y0, ty)
        return dict(x0=x0, y0=y0, x1=x1, y1=min(1690, ty + s * H - 1), r=60, s=s, tx=tx, ty=ty, pop=float(pop), full=0.0, sub=min(1500, max(1440, ty + s * chin + 100)), hy=(225, (ty + s * top if pop else y0) - 20))
    if look == 'pic':
        s = 300 / fh; cx, cy, r = 265, 1190, 205; return dict(x0=cx - r, y0=cy - r, x1=cx + r, y1=cy + r, r=r, s=max(s, 2 * r / W), tx=cx - max(s, 2 * r / W) * fx, ty=cy - max(s, 2 * r / W) * (fy + fh * .48), pop=0.0, full=0.0, sub=1500, hy=(225, 600))
    s = 1.0; ty = 0.0
    tx = min(0, max(W - s * W, 540 - s * fx)); c = ty + s * chin; t = ty + s * top; sub = min(1500, max(1400, c + 105))
    return dict(x0=0, y0=0, x1=W, y1=H, r=0, s=s, tx=tx, ty=ty, pop=1.0 if top > 40 else 0.0, full=1.0, sub=sub, hy=(200, t + 40) if t > 330 else (c + 40, sub - 70))
def mix(A, B, t):
    m = {k: (A[k] + (B[k] - A[k]) * t if not isinstance(A[k], tuple) else B[k]) for k in A}; m['pop'] = min(A['pop'], B['pop']); return m
def rrmask(x0, y0, x1, y1, r):
    m = np.zeros((H, W), np.uint8); x0, y0, x1, y1, r = [int(round(v)) for v in (x0, y0, x1, y1, r)]; r = max(0, min(r, (x1 - x0) // 2, (y1 - y0) // 2))
    if r < 2: cv2.rectangle(m, (x0, y0), (x1 - 1, y1 - 1), 255, -1); return m
    cv2.rectangle(m, (x0 + r, y0), (x1 - r, y1), 255, -1); cv2.rectangle(m, (x0, y0 + r), (x1, y1 - r), 255, -1)
    for p in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)): cv2.circle(m, p, r, 255, -1, cv2.LINE_AA)
    return m
MC = {}
def paste(cv, img, m, x0, y0, x1, y1):
    a, b, c, d = max(0, int(x0) - 2), max(0, int(y0) - 2), min(W, int(x1) + 3), min(H, int(y1) + 3); q = m[b:d, a:c, None].astype(np.uint16); r = cv[b:d, a:c]; r[:] = ((r * (255 - q) + img[b:d, a:c] * q) // 255).astype(np.uint8)
def compose(fr, L, bg, heads, eye, k=1.0, need=True):
    """背景 → 標題 → 影片畫框 → 人像探出來。k 是慢慢推近。"""
    s = L['s'] * k; cx, cy = (L['x0'] + L['x1']) / 2, (L['y0'] + L['y1']) / 2; tx = cx + (L['tx'] - cx) * k; ty = cy + (L['ty'] - cy) * k; M = np.float32([[s, 0, tx], [0, s, ty]])
    im = cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if L['r'] < 1 and L['full'] > .99: cv = im
    else:
        cv = bg.copy(); key = tuple(int(round(L[z])) for z in ('x0', 'y0', 'x1', 'y1', 'r'))
        if key not in MC:
            if len(MC) > 6: MC.clear()
            MC[key] = (rrmask(key[0] - 10, key[1] - 10, key[2] + 10, key[3] + 10, key[4] + 10), rrmask(*key))
        for h in heads: blit(cv, *h)
        o, i = MC[key]; x0, y0, x1, y1, _ = key; white = np.full_like(cv, 255); paste(cv, white, o, x0 - 10, y0 - 10, x1 + 10, y1 + 10); paste(cv, im, i, x0, y0, x1, y1)
    if L['pop'] > .05 and (heads or not (L['r'] < 1 and L['full'] > .99)) and need:
        full = cv is im; src = im.copy() if full else im
        if full:
            for h in heads: blit(cv, *h)
        m = eye.mask(fr); Ms = np.float32([[s * 2, 0, tx], [0, s * 2, ty]]); y1 = H if full else int(min(H, L['y0'] + 60)); hb = max(int(h[2] + h[0].shape[0] * h[3] / 2) for h in heads) if full else y1; y1 = min(y1, max(8, hb))
        a = cv2.warpAffine(m, Ms, (W, y1), flags=cv2.INTER_LINEAR) * min(1, L['pop'])
        a[:max(0, int(ty) + 3)] = 0
        if not full: a[:, :int(L['x0'])] = 0; a[:, int(L['x1']):] = 0
        ys = np.where(a.max(1) > .02)[0]
        if len(ys): y0 = ys[0]; q = a[y0:y1, :, None]; cv[y0:y1] = (cv[y0:y1] * (1 - q) + src[y0:y1] * q).astype(np.uint8)
    return cv
def morph(A, B, t):
    """兩刀中間補幾格，頭不會突然跳一下。"""
    a, b = [cv2.cvtColor(cv2.resize(x, (270, 480), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for x in (A, B)]
    fl = cv2.resize(cv2.calcOpticalFlowFarneback(a, b, None, .5, 4, 25, 3, 7, 1.5, 0), (W, H)) * 4; gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    p = cv2.remap(A, gx - fl[..., 0] * t, gy - fl[..., 1] * t, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); q = cv2.remap(B, gx + fl[..., 0] * (1 - t), gy + fl[..., 1] * (1 - t), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); return cv2.addWeighted(p, 1 - t, q, t, 0)
def calm(A, B):
    """前後兩格差不多才補格；手、臉動太大就直接切，不然會有疊影。"""
    a, b = [cv2.cvtColor(cv2.resize(x, (135, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for x in (A, B)]
    f = np.linalg.norm(cv2.calcOpticalFlowFarneback(a, b, None, .5, 4, 25, 3, 7, 1.5, 0), axis=2); return np.percentile(f, 95) < 6 and np.percentile(cv2.absdiff(a, b), 97) < 60
def grade(img_face):
    """臉太暗就提亮，顏色暖一點。回傳對照表。"""
    y = float(np.median(cv2.cvtColor(img_face, cv2.COLOR_BGR2GRAY))) / 255 if img_face.size else .5; g = min(1.0, max(.72, math.log(.56) / math.log(max(.08, min(.9, y))))) if y < .56 else 1.0
    x = np.arange(256) / 255.0; c = x ** g; c = c + .05 * np.sin((c - .5) * 2 * math.pi) * .6; T = lambda k: np.clip(c * k * 255, 0, 255).astype(np.uint8); return np.dstack([T(.975), T(1.0), T(1.02)]).reshape(256, 1, 3)

# ---------- 時間軸 ----------
def load(src, wd):
    SENT = json.load(open(os.path.join(wd, 'words.json'), encoding='utf8')); P = json.load(open(os.path.join(wd, 'plan.json'), encoding='utf8')); wav = audio(src)
    scenes, err = resolve(P, SENT); allw = sorted((a, b) for s in SENT for w, a, b in s['words']); t = 0
    for sc in scenes:
        sc['t0'] = t
        for c in sc['cl']:
            c['p'] = cutup(c['words'], wav, allw); c['t0'] = t; mp = []
            for a, b in c['p']: mp.append((a, b, t)); t = round((t + b - a) * FPS) / FPS
            def nt(x, mp=mp):
                for a, b, o in mp:
                    if x < a: return o
                    if x <= b: return o + x - a
                return mp[-1][2] + mp[-1][1] - mp[-1][0] if mp else 0
            c['out'] = [(ch, nt(a), nt(b)) for ch, a, b in c['cs']]; c['t1'] = t
        sc['t1'] = t; sc['lines'] = []; cur = []; prev = None
        def flush():
            nonlocal cur
            while cur and not cur[0][0].strip(): cur.pop(0)
            if cur:
                p = [0] + chunks(''.join(x[0] for x in cur), 9.6) + [len(cur)]; sc['lines'] += [cur[a:b] for a, b in zip(p, p[1:]) if ''.join(x[0] for x in cur[a:b]).strip()]
            cur = []
        for c in sc['cl']:
            if prev is not None and (c['n'][0] != prev + 1 or c.get('own')): flush()
            for ch in c['out']:
                if ch[0] in '，。！？、,!?﹐': flush()
                else:
                    if cur and ch[1] - cur[-1][2] > .5: flush()
                    cur.append(ch)
            prev = c['n'][-1]
        flush()
    return P, scenes, err, wav, t

def warn(P, scenes, total):
    w = []; body = ''.join(ch[0] for sc in scenes for c in sc['cl'] for ch in c['cs'])
    if total > 75: w.append('太長：%.0f 秒。長輩的臉書影片 30–60 秒最好，再刪。' % total)
    for s in scenes:
        x = ''.join(ch[0] for c in s['cl'] for ch in c['cs'])
        if s.get('head') and re.search(r'.(但現在|但是現在|可是現在)', x): w.append('「%s」這場講到「但現在」，拆成兩場，換一個標題。' % s['head'])
    if scenes and scenes[0]['t1'] > 7: w.append('第一場 %.0f 秒太長。開頭 3–6 秒要講完最吸引人的那句。' % scenes[0]['t1'])
    if scenes and len({s.get('look', 'talk') for s in scenes}) < 2 and total > 15: w.append('整支只有一種版面。至少用一次 stage。')
    ns = [n for sc in scenes for c in sc['cl'] for n in c['n']]
    if ns and ns == sorted(ns) and len(ns) > 5: w.append('順序跟原片一樣。確定最吸引人的那句已經在最前面了嗎？')
    for s in scenes:
        if width(s.get('head', '').replace('|', ''), 1) > 13: w.append('標題太長：%s' % s['head'])
        if s['t1'] - s['t0'] > 16: w.append('「%s」這場 %.0f 秒，太久沒換畫面，拆成兩場。' % (s.get('head', '沒標題'), s['t1'] - s['t0']))
    said = plain(''.join(ch[0] for sc in scenes for c in sc['cl'] for ch in c['cs']) + ''.join(x for s in scenes for x in s.get('said', [])))
    for s in scenes:
        for c in s['cl']:
            for x in c['at']:
                if plain(x) not in said: w.append('小標籤「%s」不是影片裡講過的字。沒講過的不要寫。' % x)
    if re.search(r'治病|治好|減肥|瘦身|降血壓|降血糖|排毒|增強免疫|保證|穩賺', body): w.append('有療效或保證賺錢的話，整句刪掉。')
    return w

def plan(src, wd):
    P, scenes, err, _, total = load(src, wd); print('主題：%s\n成片約 %.0f 秒\n' % (P.get('idea', '（沒寫）'), total))
    for i, s in enumerate(scenes): print('%d｜%5.1f–%5.1f｜%-5s｜%s\n   %s' % (i + 1, s['t0'], s['t1'], s.get('look', 'talk'), s.get('head', ''), '／'.join(''.join(ch[0] for ch in l) for l in s['lines'])))
    print(); [print('✗ ' + e) for e in err]; [print('△ ' + e) for e in warn(P, scenes, total)]
    print('把上面的講稿從頭唸一遍：沒看過原片的人聽得懂嗎？接得順嗎？'); return err

def music(P, total, wd):
    n = P.get('music', 'ukulele'); f = os.path.join(HERE, 'music', n + '.mp3'); return f if os.path.exists(f) else None
def wavr(f): x = run([ff(), '-v', 'error', '-i', f, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-']).stdout; return np.frombuffer(x, np.float32).copy()

def feel(src, scenes, eye, tone):
    """每一場抽幾格，量臉和頭頂在哪裡。"""
    for sc in scenes:
        fs, tops = [], []; mids = [(p[0] + p[1]) / 2 for c in sc['cl'] for p in c['p']]; mids = mids[::max(1, len(mids) // 8)][:9]
        for t in mids:
            for fr in frames(src, t, 1, tone):
                f = eye.face(fr); m = eye.mask(fr, False); sc.setdefault('one', fr.copy())
                if f: 
                    fs.append(f); col = m[:, max(0, int(f[0] / 2)):max(1, int((f[0] + f[2]) / 2))]; r = np.where(col.max(1) > .5)[0]; tops.append(r[0] * 2 if len(r) else f[1])
        if fs: a = np.array([x[:4] for x in fs]); lo = np.min(a[:, 1]); sc['F'] = (float(np.median(a[:, 0] + a[:, 2] / 2)), float(np.median(a[:, 1])), float(np.max(a[:, 1] + a[:, 3])), float(np.median(tops)))
        else: sc['F'] = None
    ok = [s['F'] for s in scenes if s['F']] or [(540., 560., 1100., 330.)]
    mid = np.median(np.array(ok), 0)
    for s in scenes:
        F = s['F'] or tuple(mid)
        if abs((F[2] - F[1]) / max(1, mid[2] - mid[1]) - 1) > .3: F = (F[0], min(F[1], mid[1]), max(F[2], mid[2]), min(F[3], mid[3]))      # 這場量到怪怪的臉，參考整支
        s['F'] = (F[0], F[1], F[2], min(F[3], max(0, F[1] - .16 * (F[2] - F[1]))) if F[3] > 40 else F[3])

def make(src, wd):
    t00 = time.time(); src = os.path.abspath(src); P, scenes, err, wav, total = load(src, wd)
    if err or not scenes: sys.exit('\n'.join(['plan.json 要改：'] + err))
    T = THEME.get(P.get('theme'), THEME['sun']); tone = probe(src); eye = Eye(); feel(src, scenes, eye, tone); one = scenes[0]['one']; f = eye.face(one)
    lut = grade(one[int(f[1]):int(f[1] + f[3]), int(max(0, f[0])):int(f[0] + f[2])] if f else one)
    here = lambda p: p if os.path.isabs(p) else os.path.join(wd, p)
    base = (cover_fit(here(P['bg'])) if P.get('bg') and os.path.exists(here(P['bg'])) else None); base = paper(T) if base is None else base; hot = [h for h in P.get('hot', []) if h]
    sfx = []; boxes = []; subs = []
    for i, s in enumerate(scenes):
        look = s.get('look', 'talk'); im = None; s['vid'] = None
        if s.get('img') and os.path.exists(here(s['img'])):
            if VID.search(s['img']): s['vid'] = frames(here(s['img']), float(s.get('from', 0)), int(round((s['t1'] - s['t0']) * FPS)) + 2, probe(here(s['img']))); im = next(s['vid'], None); im = None if im is None else im.copy()
            else: im = cover_fit(here(s['img']))
        if look == 'pic' and im is None: look = 'stage'
        if look == 'talk' and s['F'][2] > 1400: look = 'stage'      # 臉太近、下巴太低，滿版放不下字幕
        s['L'] = L = layout(look, s['F']); s['bg'] = im if look == 'pic' else base; s['pic'] = look == 'pic'; hd = s.get('head') or (P.get('title', '') if i == 0 else ''); s['heads'] = []; items = [(x, max(c['t0'] + .1, s['t0'] + (2.0 if s.get('head') or i == 0 else .5)) + .3 * j) for c in s['cl'] for j, x in enumerate(c['at'])]
        y0, y1 = L['hy']; full = L['full'] > .5
        if hd:
            sp = head_sp(hd, T); hs = [x.shape[0] - 52 for x in sp]; tot = sum(hs) + 8 * (len(hs) - 1); room = y1 - y0; k = min(1.0, max(.4, room / tot)); y = y0 + (room - tot * k) / 2 if not full else (y0 if y0 < 200 else y0)
            for x, h in zip(sp, hs): s['heads'].append([x, W / 2, y + h * k / 2, k]); y += (h + 8) * k
            if full: s['htime'] = 3.2
            if items: s['htime'] = min(s.get('htime', 99), min(t for _, t in items) - s['t0'] - .2)      # 標題先走，換小標籤
        s['items'] = []
        if items:
            z = 84; sp = [text(x, fit(x, 520, z), T[2] if j % 2 == 0 else (255, 255, 255), box=(255, 255, 255) if j % 2 == 0 else T[3], pad=(36, 14), rad=46) for j, (x, _) in enumerate(items)]; ws = [x.shape[1] - 52 for x in sp]; rows = [[]]
            for j in range(len(sp)):
                if sum(ws[q] for q in rows[-1]) + ws[j] > 900 and rows[-1]: rows.append([])
                rows[-1].append(j)
            gap = min(150, (y1 - y0) / max(1, len(rows))); ik = min(1.0, gap / 128); yb = (y0 + y1) / 2 + gap * (len(rows) - 1) / 2
            for r, row in enumerate(rows):
                x = W / 2 - (sum(ws[j] for j in row) + 18 * (len(row) - 1)) / 2
                for j in row: s['items'].append((sp[j], 540 + (x + ws[j] / 2 - 540) * ik, yb - (len(rows) - 1 - r) * gap, items[j][1], ik)); sfx.append(('pop', items[j][1], .5)); x += ws[j] + 18
        if i: sfx.append(('swish', s['t0'] - .08, .55))
        ln = s['lines']
        for j, l in enumerate(ln):
            tx = ''.join(c[0] for c in l).strip(); a = max(l[0][1], s['t0'] + .24 if i else 0); b = min(l[-1][2] + .3, ln[j + 1][0][1] if j + 1 < len(ln) else s['t1']); subs.append((a, max(b, a + .2), text(tx, fit(tx, 900, 92), (255, 255, 255), 11, (20, 16, 16), hot=[h for h in hot if h in tx]), L['sub'], tx))
    tail = 2.3 if P.get('end') else .4; dur = total + tail; N = int(round(dur * FPS)); vf = os.path.join(wd, 'v.mp4')
    out = subprocess.Popen([ff(), '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '19', '-maxrate', '7M', '-bufsize', '14M', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', vf], stdin=subprocess.PIPE)
    n = 0; last = None; TR = 11; pick = []; bad = []; hid = []; sheet = []; every = max(1, N // 12)
    def put(fr, i, nn, endt=None):
        s = scenes[i]; t = nn / FPS; loc = t - s['t0']; L = s['L']; q = nn - round(s['t0'] * FPS)
        if endt is not None: L, loc, q = E['L'], endt, int(endt * FPS); bg, hs = E['bg'], E['heads']; pv = s['L']; pbg = s['bg']
        else: bg, hs = s['bg'], s['heads']; pv = scenes[i - 1]['L'] if i else None; pbg = scenes[i - 1]['bg'] if i else None
        if s['pic'] and endt is None and s['vid']:
            g = next(s['vid'], None)
            if g is not None: s['bg'] = bg = g.copy()
        elif s['pic'] and endt is None: z = 1.03 + .05 * min(1, loc / 8); bg = cv2.warpAffine(bg, np.float32([[z, 0, W * (1 - z) / 2], [0, z, H * (1 - z) / 2]]), (W, H))
        k = 1.0 + .035 * min(1, loc / 9)
        if pv is not None and q < TR and pv is not L: L = mix(pv, L, ease((q + 1) / TR)); k = 1 + (k - 1) * q / TR
        H_ = []; lim = s.get('htime') if endt is None else None
        for j, (sp, cx, cy, kk) in enumerate(hs):
            a = bounce((loc - .10 - .13 * j) / .32) if not (i == 0 and endt is None) else bounce((loc + .22 - .10 * j) / .32)
            if lim and loc > lim: a *= 1 - ease((loc - lim) / .25)
            if a > .02: H_.append((sp, cx, cy, kk * a))
        cv = compose(cv2.LUT(fr, lut), L, bg, H_, eye, k); drawn = []
        if endt is None:
            for sp, cx, cy, at, ik in s['items']:
                if t >= at: blit(cv, sp, cx, cy, ik * bounce((t - at) / .28)); drawn.append((cx, cy, sp))
            for a, b, sp, y, tx in subs:
                if a <= t < b: blit(cv, sp, W / 2, y, .92 + .08 * ease((t - a) / .1)); drawn.append((W / 2, y, sp))
        if nn % 15 == 7 and q >= TR:                 # 自己檢查：字有沒有壓到臉
            f = eye.face(fr)
            if f:
                pic = L; X = lambda x: L['tx'] + L['s'] * x; Y = lambda y: L['ty'] + L['s'] * y; fb = (X(f[0]), max(L['y0'] if L['pop'] < .5 else 0, Y(f[1])), X(f[0] + f[2]), Y(f[1] + f[3]))
                if not L['full'] and L['pop'] and hs and H_ and Y(f[1]) - .16 * (fb[3] - fb[1]) < max(h[1 + 1] + h[0].shape[0] * h[3] / 2 - 40 for h in H_) - 90: hid.append(round(t, 1))
                for cx, cy, sp in drawn:
                    h, w = sp.shape[0] - 74, sp.shape[1] - 74; ov = min(fb[3], cy + h / 2) - max(fb[1], cy - h / 2)
                    if ov > .06 * (fb[3] - fb[1]) and min(fb[2], cx + w / 2) > max(fb[0], cx - w / 2): bad.append(round(t, 1)); os.environ.get('DBG') and print(round(t, 1), [int(v) for v in fb], int(cy), h)
                g = cv2.cvtColor(cv2.resize(fr, (270, 480)), cv2.COLOR_BGR2GRAY); pick.append((f[4] * 4 + min(1.0, cv2.Laplacian(g, cv2.CV_64F).var() / 400), nn, fr.copy())); pick.sort(key=lambda z: -z[0]); del pick[6:]
        if nn % every == every // 2: sheet.append(cv2.resize(cv, (270, 480), interpolation=cv2.INTER_AREA))
        out.stdin.write(cv.tobytes()); return cv
    voice = []; full = wavr(src); O = 0.0; op = P.get('open') or {}
    if op.get('video') and os.path.exists(here(op['video'])):          # 開場先放一小段真的畫面和聲音
        v0 = here(op['video']); fa = float(op.get('from', 0)); m = int(round(min(4, float(op.get('sec', 2))) * FPS)); sp = None
        if op.get('sub'): z = fit(op['sub'], 900, 92); sp = text(op['sub'], z, (255, 255, 255), 11, (20, 16, 16))
        for q, fr in enumerate(frames(v0, fa, m, probe(v0))):
            z = 1.0 + .06 * q / m; cv = cv2.warpAffine(fr, np.float32([[z, 0, W * (1 - z) / 2], [0, z, H * .4 * (1 - z)]]), (W, H)); O += 1 / FPS
            if sp is not None: blit(cv, sp, W / 2, 1440, .92 + .08 * ease(q / 3))
            out.stdin.write(cv.tobytes())
        x = wavr(v0)[int(fa * SR):][:int(round(O * SR))].copy(); x = np.pad(x, (0, int(round(O * SR)) - len(x))); x *= .11 / (np.sqrt(np.mean(x ** 2)) + 1e-6) if np.abs(x).max() > .01 else 0; x[-2400:] *= np.linspace(1, 0, 2400, dtype=np.float32); voice.append(np.clip(x, -.9, .9).astype(np.float32))
    for i, s in enumerate(scenes):
        for ci, c in enumerate(s['cl']):
            for pi, (a, b) in enumerate(c['p']):
                m = int(round((b - a) * FPS)); got = 0; x = full[int(a * SR):int(a * SR) + int(round(m * SR / FPS))].copy(); x = np.pad(x, (0, int(round(m * SR / FPS)) - len(x))); r = np.linspace(0, 1, 480, dtype=np.float32); x[:480] *= r; x[-480:] *= r[::-1]; voice.append(x); same = n > round(s['t0'] * FPS); blend = None
                for fr in frames(src, a, m, tone):
                    if got == 0 and same and last is not None:
                        blend = last if calm(last, fr) else None
                    f2 = morph(blend, fr, (got + 1) / 6) if blend is not None and got < 5 else fr
                    put(f2, i, n); n += 1; got += 1; keep = fr
                while got < m: put(keep, i, n); n += 1; got += 1
                last = keep.copy()
    E = {}
    if P.get('end'):
        def finish_end():
            E['heads'] = []; sp = head_sp(P['end'], T); y0, y1 = E['L']['hy']; hs = [x.shape[0] - 52 for x in sp]; tot = sum(hs) + 8 * (len(hs) - 1); k = min(1, (y1 - y0) / tot); y = y0 + (y1 - y0 - tot * k) / 2
            for x, h in zip(sp, hs): E['heads'].append([x, W / 2, y + h * k / 2, k]); y += (h + 8) * k
        E['L'] = layout('stage', scenes[-1]['F']); E['bg'] = base; finish_end()
        if scenes[-1]['L'] == E['L']: scenes[-1]['L'] = dict(E['L'])
        sfx.append(('ding', total + .1, .45))
    if E and (P.get('cover') or {}).get('at') is not None:
        g = next(iter(frames(src, float(P['cover']['at']), 1, tone)), None); f = g is not None and eye.face(g)
        if f:
            last = g; m = eye.mask(g, False)[:, max(0, int(f[0] / 2)):max(1, int((f[0] + f[2]) / 2))]; q = np.where(m.max(1) > .5)[0]; E['L'] = layout('stage', (f[0] + f[2] / 2, f[1], f[1] + f[3], q[0] * 2 if len(q) else f[1])); finish_end()
    C = P.get('cover') or {}
    if E and C.get('photo') and os.path.exists(here(C['photo'])):      # 結尾也用封面那張照片
        g = next(iter(frames(here(C['photo']), float(C.get('from', 0)), 1, probe(here(C['photo'])))), None) if VID.search(C['photo']) else cover_fit(here(C['photo']))
        if g is not None: last = g; E['L'] = layout('stage', (540, 500, 860, 0)); finish_end()
    eye.prev = None; e = 0
    while n < N: put(last, len(scenes) - 1, n, e / FPS if E else None); n += 1; e += 1
    out.stdin.close(); out.wait()
    # 聲音：人聲、真的配樂（講話時自動變小）、音效
    dur += O; total += O; t9 = 0
    v = np.concatenate(voice); M = int(dur * SR); v = np.pad(v, (0, max(0, M - len(v))))[:M]; fxs = np.zeros(M, np.float32)
    for nm, t, g in sfx:
        q = wavr(os.path.join(HERE, 'sfx', nm + '.wav')); q = q / (np.abs(q).max() + 1e-6) * g * .30; p = max(0, int((t + O) * SR)); e = min(M, p + len(q)); fxs[p:e] += q[:e - p]
    for nm, x in (('voice', v), ('fx', fxs)): np.clip(x, -1, 1).astype(np.float32).tofile(os.path.join(wd, nm + '.f32'))
    mu = music(P, dur, wd); raw = lambda nm: ['-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', os.path.join(wd, nm + '.f32')]; g = float(P.get('music_level', 1)); t9 = max(0, dur - 1.6)
    A = "[1:a]highpass=f=85,afftdn=nr=10:nf=-42,equalizer=f=3000:t=q:w=1.2:g=2.5,acompressor=threshold=-20dB:ratio=2.6:attack=8:release=160,loudnorm=I=-15.5:TP=-2:LRA=7,aresample=48000,asplit[vo][key];"
    if mu: A += f"[3:a]aresample=48000,pan=mono|c0=0.5*c0+0.5*c1,volume=VOL,afade=t=in:d=0.4,afade=t=out:st={t9:.2f}:d=1.6[m0];[m0][key]sidechaincompress=threshold=0.06:ratio=2:attack=30:release=500[m];[vo][m][2:a]amix=inputs=3:duration=first:normalize=0"
    else: A += "[key]anullsink;[vo][2:a]amix=inputs=2:duration=first:normalize=0"
    A += ",loudnorm=I=-14:TP=-1.5:LRA=9,aresample=48000,alimiter=limit=0.84:level=0,aformat=channel_layouts=stereo[a]"
    gap = None
    if mu:
        try:
            B = A.replace('VOL', '1').split('[vo][m][2:a]')[0]; q = [np.frombuffer(run([ff(), '-v', 'error', '-i', vf] + raw('voice') + raw('fx') + ['-stream_loop', '-1', '-i', mu, '-filter_complex', B + ('[m]anullsink;[vo]anull[z]' if k == 'vo' else '[vo]anullsink;[m]anull[z]'), '-map', '[z]', '-t', '%.2f' % total, '-ac', '1', '-ar', '8000', '-f', 'f32le', '-']).stdout, np.float32) for k in ('vo', 'm')]; z = min(map(len, q)); db = lambda x: 10 * np.log10(np.mean(x ** 2) + 1e-12); gap = db(q[0][:z]) - db(q[1][:z])
        except (SystemExit, Exception): pass
    v0 = min(4.0, max(.1, 10 ** ((gap - 12) / 20))) if gap is not None else 1.2; A = A.replace('VOL', '%.3f' % (v0 * g)); gap = None if gap is None else gap - 20 * math.log10(v0 * g)
    run([ff(), '-y', '-v', 'error', '-i', vf] + raw('voice') + raw('fx') + (['-stream_loop', '-1', '-i', mu] if mu else []) + ['-filter_complex', A, '-map', '0:v', '-map', '[a]', '-t', '%.3f' % dur, '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', os.path.join(wd, 'out.mp4')])
    for f in ('voice.f32', 'fx.f32', 'v.mp4'): os.remove(os.path.join(wd, f))
    cv2.imencode('.jpg', np.vstack([np.hstack(sheet[:6]), np.hstack(sheet[6:12])]) if len(sheet) >= 12 else np.hstack(sheet))[1].tofile(os.path.join(wd, 'check.jpg'))
    cover(src, wd, P, T, eye, lut, tone, pick)
    rep = '原片 %.0f 秒 → 成片 %.0f 秒，%d 場，%d 刀，算圖 %.1f 分鐘\n' % (len(wav) / 16000, dur, len(scenes), sum(len(c['p']) for s in scenes for c in s['cl']), (time.time() - t00) / 60)
    rep += ('✗ 字壓到臉的秒數：%s\n' % sorted(set(bad)) if bad else '✓ 字沒有壓到臉\n') + ('✗ 標題被頭擋住的秒數：%s（把那場改成 talk，或標題寫短）\n' % sorted(set(hid)) if len(set(hid)) > 1 else '') + ('✓' if mu else '✗') + ' 配樂 %s%s\n' % (P.get('music', 'ukulele'), '' if gap is None else '，比人聲低 %.0f dB' % gap) + '\n'.join('△ ' + x for x in warn(P, scenes, total)); open(os.path.join(wd, 'report.txt'), 'w', encoding='utf8').write(rep); print(rep)

def photo_top(p, eye):
    """照片裡最高的那張臉，上面留一點頭髮的位置。"""
    q = eye.f.detect(cv2.resize(p, (270, 480), interpolation=cv2.INTER_AREA))[1]
    return 0 if q is None else float(max(0, min(H - 1105 / .8, min(b[1] - .75 * b[3] for b in q) * 4)))
def cover(src, wd, P, T, eye, lut, tone, pick):
    """封面：最好看的一格去背、加白邊，大標題放頭後面。"""
    C = P.get('cover') or {}; fr = None
    if C.get('at') is not None: fr = next(iter(frames(src, float(C['at']), 1, tone)), None)
    if fr is None: fr = pick[0][2] if pick else next(iter(frames(src, 0, 1, tone)))
    here = lambda p: p if os.path.isabs(p) else os.path.join(wd, p); photo = None
    if C.get('photo') and os.path.exists(here(C['photo'])):                 # 用另一張照片／影片的一格當封面主角
        photo = next(iter(frames(here(C['photo']), float(C.get('from', 0)), 1, probe(here(C['photo'])))), None) if VID.search(C['photo']) else cover_fit(here(C['photo']))
    f = eye.face(fr) or (300, 500, 480, 600, 0); m = eye.mask(fr, False); im = cv2.LUT(fr, lut); bg = C.get('bg') or P.get('bg'); bg = bg and (bg if os.path.isabs(bg) else os.path.join(wd, bg)); cv = cover_fit(bg) if bg and os.path.exists(bg) else None
    if cv is None:
        cv = paper(T); o = Image.new('RGBA', (W, H)); d = ImageDraw.Draw(o)
        for i in range(18): a = math.radians(i * 20); b = math.radians(i * 20 + 9); d.polygon([(540, 1150), (540 + 1900 * math.cos(a), 1150 + 1900 * math.sin(a)), (540 + 1900 * math.cos(b), 1150 + 1900 * math.sin(b))], fill=(255, 255, 255, 62))
        cv = Image.fromarray(cv[..., ::-1]).convert('RGBA'); cv.alpha_composite(o); cv = np.asarray(cv.convert('RGB'))[..., ::-1].copy()
    r = np.where(m[:, max(0, int(f[0] / 2)):int((f[0] + f[2]) / 2) + 1].max(1) > .5)[0]; top = r[0] * 2 if len(r) else f[1]; cut = top < 24 or photo is not None; head = 815; fc = f[0] + f[2] / 2; s = max(.8, 600 / f[3], (H - head + 4) / max(1, H - top)); s = min(1.5, max(s, 1.0 + 1e-3)); tx = min(0, max(W - s * W, 540 - s * fc)); ty = max(H + 2 - s * H, head - s * top)
    M = np.float32([[s, 0, tx], [0, s, ty]]); a = cv2.warpAffine(m, np.float32([[s * 2, 0, tx], [0, s * 2, ty]]), (W, H)); a[:max(0, int(ty) + 1)] = 0; im = cv2.warpAffine(im, M, (W, H), borderMode=cv2.BORDER_REPLICATE); sh = head_sp(C.get('title') or P.get('title') or '今天的故事', T, 230, 1000); hs = [x.shape[0] - 52 for x in sh]; k = min(1.0, (head - 275) / (sum(hs) + 10)); y = 255
    for x, h in zip(sh, hs): blit(cv, x, W / 2, y + h * k / 2, k); y += (h + 10) * k
    if cut:                                          # 原片頭頂被切掉：放進圓框，不硬去背
        mk = rrmask(110, head + 20, 970, H + 80, 90); wt = rrmask(94, head + 4, 986, H + 80, 104); s = max(.86, min(1.1, 560 / f[3])); im = cv2.warpAffine(cv2.LUT(fr, lut), np.float32([[s, 0, min(110, max(970 - s * W, 540 - s * (f[0] + f[2] / 2)))], [0, s, head + 20]]), (W, H), borderMode=cv2.BORDER_REPLICATE); im = im if photo is None else cv2.warpAffine(photo, np.float32([[.8, 0, 108], [0, .8, head + 20 - .8 * photo_top(photo, eye)]]), (W, H), borderMode=cv2.BORDER_REPLICATE); paste(cv, np.full_like(cv, 255), wt, 90, head, 990, H); paste(cv, im, mk, 108, head + 18, 972, H)
    else:
        e = cv2.GaussianBlur(cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))), (5, 5), 0)[..., None]; cv = (cv * (1 - e) + 255 * e).astype(np.uint8); q = a[..., None]; cv = (cv * (1 - q) + im * q).astype(np.uint8)
    cv2.imencode('.jpg', cv, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tofile(os.path.join(wd, 'cover.jpg'))

def faces(src, wd):
    """挑封面用：整支抽很多格，留下臉最正、最清楚的 12 格，只給看臉的特寫。"""
    try:
        tone = probe(src); d = len(audio(src)) / 16000; eye = Eye(); c = []; n = int(min(90, max(24, d / 1.5)))
        for i in range(n):
            t = d * (i + .5) / n
            for fr in frames(src, t, 1, tone):
                f = eye.face(fr)
                if not f: continue
                x, y, w, h = [int(v) for v in f[:4]]; q = fr[max(0, y - h // 5):y + h + h // 8, max(0, x - w // 5):x + w + w // 5]; g = cv2.cvtColor(cv2.resize(q, (240, 300)), cv2.COLOR_BGR2GRAY); c.append((f[4] * 3 + min(1.0, cv2.Laplacian(g, cv2.CV_64F).var() / 500), t, cv2.resize(q, (300, 375))))
        c = sorted(sorted(c, key=lambda z: -z[0])[:12], key=lambda z: z[1]); o = []
        for _, t, q in c: cv2.rectangle(q, (0, 0), (120, 44), (0, 0, 0), -1); cv2.putText(q, '%.1f' % t, (8, 33), 0, 1.0, (255, 255, 255), 2); o.append(q)
        if not o: print('整支影片找不到臉'); return
        o += [np.zeros_like(o[0])] * (12 - len(o)); cv2.imencode('.jpg', np.vstack([np.hstack(o[:6]), np.hstack(o[6:])]))[1].tofile(os.path.join(wd, 'faces.jpg')); print('臉部縮圖：' + os.path.join(wd, 'faces.jpg') + '（左上角是秒數，挑眼睛張開、有笑容的）')
    except Exception as e: print('臉部縮圖沒做成：%s' % type(e).__name__)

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
    say(True, 'OpenCV／ffmpeg', cv2.__version__)
    t0 = time.time(); src = os.path.join(wd, 'test.mp4')
    run([ff(), '-y', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=0x2f6f8f:s=720x1280:r=30:d=6', '-f', 'lavfi', '-i', "aevalsrc='0.3*sin(2*PI*220*t)*(lt(t,2)+gt(t,4))':s=44100:d=6", '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', src])
    save(by_sound(audio(src)), wd)
    json.dump({'idea': '測試', 'title': '剪片|測試成功', 'end': '可以開始了', 'scenes': [{'look': 'stage', 'clips': [{'n': 2, 'sub': '第二段搬到前面'}]}, {'look': 'talk', 'clips': [{'n': 1, 'sub': '第一段放後面'}]}]}, open(os.path.join(wd, 'plan.json'), 'w', encoding='utf8'), ensure_ascii=False)
    make(src, wd); sec = time.time() - t0; say(os.path.getsize(os.path.join(wd, 'out.mp4')) > 9999, '試剪成功：' + os.path.join(wd, 'out.mp4'), '%.0f 秒做完；1 分鐘的成片大約要 %.0f 分鐘' % (sec, sec / 6 * 60 / 60 * 1.3 + 1))
    for f in ('plan.json', 'words.json', 'sentences.txt'): os.remove(os.path.join(wd, f))

if __name__ == '__main__':
    if len(sys.argv) < 4 or sys.argv[1] not in ('check', 'listen', 'plan', 'make'): sys.exit(__doc__)
    os.makedirs(sys.argv[3], exist_ok=True); globals()[sys.argv[1]](sys.argv[2], sys.argv[3])

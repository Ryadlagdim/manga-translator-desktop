"""Manga Translator Desktop: traducteur de manga anglais vers arabe, version locale.

Un seul fichier, pour que le depot reste lisible et que PyInstaller n'ait qu'un point
d'entree. Les modeles se telechargent au premier lancement (374 Mio) et tournent hors ligne,
sauf la traduction qui utilise le meme service que le site quand il y a une connexion.
"""
# ==================== py ====================
"""Modele registry and downloader. Everything runs offline once downloaded."""

import hashlib
import os
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

APP_NAME = "MangaDesk"

MODELS = [
    dict(id="detector", file="detector-v4-s_int8.onnx", size=11120765,
         url="https://huggingface.co/ogkalu/comic-text-and-bubble-detector/resolve/main/detector-v4-s_int8.onnx",
         sha256="5fe9e4f576e49d4e7e8b0e029d6d3cdc252abd4694113e1cae120e62c931ea79",
         label="Detecteur de bulles RT-DETR"),
    dict(id="lines", file="PP-OCRv5_mobile_det.onnx", size=4826518,
         url="https://huggingface.co/nathanfhh/PaddleOCR-ONNX/resolve/main/PP-OCRv5_mobile_det.onnx",
         sha256="1eb7b4f7ab657ebd1c66d5f79bca7497f29768a2e3c15e52daecbba1a8e4a039",
         label="Detecteur de lignes de texte PP-OCRv5"),
    dict(id="rec", file="PP-OCRv5_server_rec.onnx", size=84503027,
         url="https://huggingface.co/nathanfhh/PaddleOCR-ONNX/resolve/main/PP-OCRv5_server_rec.onnx",
         sha256="cc5721136a5f100e5f4394bb724920da88f3d9a39aaf93b5f043e33336ebbf5a",
         label="Lecteur de texte PP-OCRv5 server"),
    dict(id="dict", file="ppocrv5_dict.txt", size=74012,
         url="https://huggingface.co/nathanfhh/PaddleOCR-ONNX/resolve/main/ppocrv5_dict.txt",
         sha256="d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b",
         label="Dictionnaire du lecteur"),
    dict(id="lama", file="lama_fp32.onnx", size=208044816,
         url="https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
         sha256="1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
         label="Effacement LaMa"),
    dict(id="mt", file="translate-en_ar-1_0.argosmodel", size=88502631,
         url="https://argos-net.com/v1/translate-en_ar-1_0.argosmodel",
         label="Traduction anglais vers arabe"),
]


def models_dir() -> Path:
    env = os.environ.get("MANGADESK_MODELS")
    if env:
        return Path(env)
    if sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / APP_NAME / "models"
    return Path.home() / ".local" / "share" / APP_NAME / "models"


def path_for(model_id: str) -> Path:
    for m in MODELS:
        if m["id"] == model_id:
            return models_dir() / m["file"]
    raise KeyError(model_id)


def total_bytes() -> int:
    return sum(m["size"] for m in MODELS)


def missing() -> list:
    return [m for m in MODELS if not path_for(m["id"]).is_file()]


def ready() -> bool:
    return not missing()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(m: dict, progress=None) -> Path:
    dest = path_for(m["id"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    # 374 Mo sur une connexion qui tombe, ca arrive: les octets deja recus sont
    # gardes et la tentative suivante demande au serveur seulement la suite, au
    # lieu de reprendre le meme fichier a zero.
    have = part.stat().st_size if part.is_file() else 0
    if have > m["size"]:
        part.unlink()
        have = 0
    headers = {"User-Agent": "MangaDesk/1.0"}
    if have:
        headers["Range"] = "bytes=%d-" % have
    req = urllib.request.Request(m["url"], headers=headers)
    done = have
    try:
        with urllib.request.urlopen(req, timeout=120) as res:
            mode = "ab"
            if have and getattr(res, "status", 200) != 206:
                # the server ignored the range: start over rather than glue two
                # copies of the same file together
                mode, done = "wb", 0
            with open(part, mode) as fh:
                while True:
                    chunk = res.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    if progress:
                        progress(m, done)
    except urllib.error.HTTPError as exc:
        if exc.code != 416:
            raise IOError(
                "%s : le serveur a repondu %s. Ce qui est recu est garde, "
                "la prochaine tentative reprendra ici." % (m["file"], exc.code)
            ) from exc
        # 416: the range starts past the end of the file, so every byte is already
        # on disk and only the rename never happened. Falling through to the checks
        # below finishes the job instead of failing for ever on this file.
    except (urllib.error.URLError, OSError) as exc:
        raise IOError(
            "%s : telechargement interrompu (%s) a %d Mo sur %d. Ce qui est recu est garde, "
            "la prochaine tentative reprendra ici." % (m["file"], exc, done // 1048576, m["size"] // 1048576)
        ) from exc
    got = part.stat().st_size
    if got != m["size"]:
        raise IOError(
            "%s : %d octets recus, %d attendus. Relance l'application, la reprise continuera ici."
            % (m["file"], got, m["size"])
        )
    want = m.get("sha256")
    if want:
        actual = sha256_of(part)
        if actual != want:
            part.unlink()
            raise IOError(
                "%s : le fichier recu ne correspond pas a l'empreinte attendue, il a ete supprime. "
                "Relance le telechargement." % m["file"]
            )
    part.replace(dest)
    return dest


def download_selftest(cut_bytes: int = 3 * 1024 * 1024) -> int:
    """Coupe un telechargement a mi-course et verifie que la reprise repart du bon octet.

    Deux choses sont verifiees et l'une ne remplace pas l'autre :
    - la reprise demande la suite, donc le premier progres repart au-dela de la
      coupure et le fichier n'est pas repris a zero ;
    - le fichier final est identique a l'original, empreinte sha256 epinglee.
    """
    m = next(x for x in MODELS if x["id"] == "detector")
    dest = path_for(m["id"])
    part = dest.with_suffix(dest.suffix + ".part")
    for p in (dest, part):
        if p.is_file():
            p.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)

    req = urllib.request.Request(m["url"], headers={"User-Agent": "MangaDesk/1.0"})
    got = 0
    with urllib.request.urlopen(req, timeout=120) as res, open(part, "wb") as fh:
        while got < cut_bytes:
            chunk = res.read(min(1 << 20, cut_bytes - got))
            if not chunk:
                break
            fh.write(chunk)
            got += len(chunk)
    if part.stat().st_size != cut_bytes:
        print("ECHEC: la coupure n'a laisse que %d octets sur %d" % (part.stat().st_size, cut_bytes))
        return 1
    print("coupure volontaire a %d octets" % part.stat().st_size)

    seen = []
    _download(m, lambda mm, done: seen.append(done))
    first = seen[0] if seen else 0
    print("premier progres apres reprise: %d octets (coupure a %d)" % (first, cut_bytes))
    resumed = first > cut_bytes
    same = sha256_of(dest) == m["sha256"]
    print("fichier final: %d / %d octets, empreinte %s"
          % (dest.stat().st_size, m["size"], "identique" if same else "DIFFERENTE"))
    if not resumed:
        print("ECHEC: le telechargement est reparti de zero au lieu de reprendre")
        return 1
    if not same:
        print("ECHEC: le fichier reassemble ne correspond pas a l'original")
        return 1
    print("REPRISE OK: reprise au bon octet, fichier final identique a l'original")
    return 0


def ensure(progress=None) -> None:
    for m in MODELS:
        if not path_for(m["id"]).is_file():
            _download(m, progress)


def argos_dir() -> Path:
    return models_dir() / "en_ar"


def ensure_argos() -> Path:
    """The Argos package is a zip: extract it once next to the model file."""
    target = argos_dir()
    if (target / "model" / "model.bin").is_file():
        return target
    archive = path_for("mt")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(models_dir())
    if not (target / "model" / "model.bin").is_file():
        raise IOError("paquet de traduction illisible")
    return target
# ==================== py ====================
"""Word check after reading, ported from the site (v64): one known substitution
turns a misread token into a real word. It is what fixes WlEE'S and friends."""

import re
from functools import lru_cache
from pathlib import Path

WORD_SUBS = [("L", "U"), ("0", "O"), ("1", "I"), ("5", "S")]
ONOMATOPOEIA = re.compile(r"^(ha|he|hi|ho|hu|ah|oh|eh|uh|hm|ts|sh|gr|ba|da|do|no|wo|ya|yo|ar|ur){2,}$", re.I)
WORDS_B64 = (
    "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"
)


@lru_cache(maxsize=1)
def load() -> frozenset:
    try:
        text = zlib.decompress(base64.b64decode(WORDS_B64)).decode("utf-8", "ignore")
    except Exception:
        return frozenset()
    return frozenset(w.strip().lower() for w in text.split() if w.strip())


def fix_token(token: str) -> str:
    raw = token or ""
    if len(raw) < 3:
        return token
    if re.search(r"[^A-Za-z0-9]", raw):
        return token
    words = load()
    if raw.lower() in words:
        return token
    if ONOMATOPOEIA.match(raw):
        return token
    if not re.search(r"[LU015]", raw):
        return token
    found = set()
    for src, dst in WORD_SUBS:
        for i, ch in enumerate(raw):
            if ch.upper() != src:
                continue
            cand = raw[:i] + dst + raw[i + 1:]
            if cand.lower() in words:
                found.add(cand)
    if len(found) != 1:
        return token
    only = found.pop()
    return only.upper() if raw.isupper() else only


def fix_text(text: str) -> str:
    return " ".join(fix_token(t) for t in str(text or "").split(" "))


def latin_leftovers(text: str) -> int:
    return sum(1 for c in str(text or "") if c.isascii() and c.isalpha())
# ==================== py ====================
"""Detection of text blocks and reading of text lines (ONNX, CPU)."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

DET_SIZE = 640
CLASSES = ["bubble", "text_bubble", "text_free"]
REC_HEIGHT = 48
REC_MAX_WIDTH = 3200


def _session(path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class Detector:
    """RT-DETR comic text and bubble detector, the model the site already uses."""

    def __init__(self, path):
        self.s = _session(path)
        ins = self.s.get_inputs()
        self.image_in = ins[0].name
        self.size_in = ins[1].name if len(ins) > 1 else None
        names = [o.name for o in self.s.get_outputs()]
        self.label_out = next((n for n in names if "label" in n.lower()), names[0])
        self.box_out = next((n for n in names if "box" in n.lower()), names[1])
        self.score_out = next((n for n in names if "score" in n.lower()), names[2])

    def detect(self, rgb, min_score=0.35, kinds=None):
        h, w = rgb.shape[:2]
        small = cv2.resize(rgb, (DET_SIZE, DET_SIZE), interpolation=cv2.INTER_AREA)
        chw = small.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        feeds = {self.image_in: chw}
        if self.size_in:
            feeds[self.size_in] = np.array([[w, h]], dtype=np.int64)
        labels, boxes, scores = self.s.run([self.label_out, self.box_out, self.score_out], feeds)
        labels = np.asarray(labels).reshape(-1)
        boxes = np.asarray(boxes).reshape(-1, 4)
        scores = np.asarray(scores).reshape(-1)
        out = []
        for q in range(scores.shape[0]):
            score = float(scores[q])
            if score < min_score:
                continue
            kind = CLASSES[int(labels[q])] if 0 <= int(labels[q]) < len(CLASSES) else str(labels[q])
            if kinds and kind not in kinds:
                continue
            x0 = max(0.0, float(boxes[q][0]))
            y0 = max(0.0, float(boxes[q][1]))
            x1 = min(float(w), float(boxes[q][2]))
            y1 = min(float(h), float(boxes[q][3]))
            if x1 - x0 < 6 or y1 - y0 < 6:
                continue
            out.append(dict(x0=x0, y0=y0, x1=x1, y1=y1, score=score, kind=kind))
        out.sort(key=lambda b: -b["score"])
        kept = []
        for b in out:
            dup = False
            for k in kept:
                ox = min(k["x1"], b["x1"]) - max(k["x0"], b["x0"])
                oy = min(k["y1"], b["y1"]) - max(k["y0"], b["y0"])
                if ox > 0 and oy > 0:
                    inter = ox * oy
                    if inter / min((k["x1"] - k["x0"]) * (k["y1"] - k["y0"]),
                                   (b["x1"] - b["x0"]) * (b["y1"] - b["y0"])) > 0.5:
                        dup = True
                        break
            if not dup:
                kept.append(b)
        kept.sort(key=lambda b: (b["y0"], b["x0"]))
        return kept[:24]


class Recognizer:
    """PP-OCRv5 server recogniser: the heavy reader the browser cannot carry."""

    def __init__(self, path, dict_path):
        self.s = _session(path)
        self.inp = self.s.get_inputs()[0].name
        self.out = self.s.get_outputs()[0].name
        self.chars = Path(dict_path).read_text(encoding="utf-8").splitlines()

    def read(self, crop_rgb):
        h, w = crop_rgb.shape[:2]
        if h < 6 or w < 6:
            return "", 0.0
        width = int(round(REC_HEIGHT * w / float(h)))
        width = max(32, min(REC_MAX_WIDTH, int(round(width / 8.0)) * 8))
        img = cv2.resize(crop_rgb, (width, REC_HEIGHT), interpolation=cv2.INTER_CUBIC)
        x = img.astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        x = x.transpose(2, 0, 1)[None]
        probs = self.s.run([self.out], {self.inp: x})[0][0]
        text, conf, ts, steps = self._decode(probs)
        if text and len(text) > 3:
            text = self._gap_spaces(text, ts, steps, img)
        return text, conf

    @staticmethod
    def _gap_spaces(text, ts, steps, img):
        """The recogniser returns no spaces: read them off the blank columns."""
        gray = img.mean(axis=2)
        height, width = gray.shape[:2]
        paper = float(np.percentile(gray, 90))
        ink = (gray < max(40.0, 0.62 * paper)).sum(axis=0)
        runs, start = [], None
        for x in range(width):
            if ink[x] == 0:
                if start is None:
                    start = x
            elif start is not None:
                runs.append((start, x)); start = None
        if start is not None:
            runs.append((start, width))
        if not runs:
            return text
        widths = sorted(b - a for a, b in runs)
        cut = max(6, widths[len(widths) // 2] * 2.2)
        spots = [int(round(((a + b) / 2.0) / width * steps)) for a, b in runs if (b - a) >= cut]
        if not spots or len(ts) < 2:
            return text
        out = []
        for i, ch in enumerate(text):
            if i > 0:
                lo, hi = ts[i - 1], ts[i]
                if any(lo < s <= hi for s in spots):
                    out.append(" ")
            out.append(ch)
        return " ".join("".join(out).split())

    def _decode(self, probs):
        idx = probs.argmax(axis=1)
        rows = np.arange(probs.shape[0])
        best = probs[rows, idx]
        if abs(float(probs[0].sum()) - 1.0) < 0.05:
            conf = best                      # the graph already returns probabilities
        else:
            shifted = probs - probs.max(axis=1, keepdims=True)
            exp = np.exp(shifted)
            conf = (exp / exp.sum(axis=1, keepdims=True))[rows, idx]
        chars = []
        scores = []
        ts = []
        prev = -1
        n = len(self.chars)
        for t in range(idx.shape[0]):
            cur = int(idx[t])
            if cur != 0 and cur != prev:
                if 1 <= cur <= n:
                    chars.append(self.chars[cur - 1])
                elif cur == n + 1:
                    chars.append(" ")
                scores.append(float(conf[t]))
                ts.append(t)
            prev = cur
        text = "".join(chars).strip()
        mean_conf = float(np.mean(scores)) if scores else 0.0
        return text, mean_conf, ts, idx.shape[0]


class LineDetector:
    """PP-OCRv5 text line detector (DB). Returns one box per text line."""

    def __init__(self, path, limit=960):
        self.s = _session(path)
        self.inp = self.s.get_inputs()[0].name
        self.out = self.s.get_outputs()[0].name
        self.limit = limit

    def detect(self, rgb, threshold=0.3):
        h, w = rgb.shape[:2]
        scale = min(1.0, self.limit / float(max(h, w)))
        nh = max(32, int(round(h * scale / 32.0)) * 32)
        nw = max(32, int(round(w * scale / 32.0)) * 32)
        img = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)
        img = (img - mean) / std
        prob = self.s.run([self.out], {self.inp: img.transpose(2, 0, 1)[None]})[0][0][0]
        mask = (prob > threshold).astype(np.uint8)
        if mask.sum() == 0:
            return []
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
        count, _labels, stats, _cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
        boxes = []
        for i in range(1, count):
            x, y, bw, bh, area = stats[i]
            if area < 40 or bw < 6 or bh < 6:
                continue
            boxes.append(dict(
                x0=x / scale, y0=y / scale,
                x1=(x + bw) / scale, y1=(y + bh) / scale,
                score=float(prob[y:y + bh, x:x + bw].mean()),
            ))
        boxes.sort(key=lambda b: (round(b["y0"] / 12.0), b["x0"]))
        return boxes
# ==================== py ====================
"""Text erasing with LaMa (ONNX, 512x512 fixed input)."""

import cv2
import numpy as np



class Inpainter:
    def __init__(self, path):
        self.s = _session(path)
        ins = self.s.get_inputs()
        self.image_in = ins[0].name
        self.mask_in = ins[1].name
        self.out = self.s.get_outputs()[0].name

    def erase(self, rgb, mask, boxes, pad=14):
        """Fill every masked pixel inside each box, one LaMa pass per box."""
        out = rgb.copy()
        h, w = rgb.shape[:2]
        for b in boxes:
            x0 = int(max(0, b["x0"] - pad)); y0 = int(max(0, b["y0"] - pad))
            x1 = int(min(w, b["x1"] + pad)); y1 = int(min(h, b["y1"] + pad))
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            if not mask[y0:y1, x0:x1].any():
                continue
            side = max(x1 - x0, y1 - y0)
            cx = (x0 + x1) // 2; cy = (y0 + y1) // 2
            sx0 = int(max(0, min(w - side, cx - side // 2)))
            sy0 = int(max(0, min(h - side, cy - side // 2)))
            sx1 = min(w, sx0 + side); sy1 = min(h, sy0 + side)
            crop = rgb[sy0:sy1, sx0:sx1]
            cmask = mask[sy0:sy1, sx0:sx1]
            ch, cw = crop.shape[:2]
            img512 = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            mask512 = (cv2.resize(cmask, (512, 512), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
            pred = self.s.run([self.out], {
                self.image_in: img512.transpose(2, 0, 1)[None],
                self.mask_in: mask512[None, None],
            })[0][0].transpose(1, 2, 0)
            filled = cv2.resize(np.clip(pred, 0, 255), (cw, ch), interpolation=cv2.INTER_LINEAR)
            region = out[sy0:sy1, sx0:sx1]
            keep = (cmask > 0)[:, :, None]
            out[sy0:sy1, sx0:sx1] = np.where(keep, filled, region).astype(np.uint8)
        return out
# ==================== py ====================
"""Arabic shaping and drawing inside a balloon."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, features

try:  # pre-shaping is only needed where FreeType has no raqm
    import arabic_reshaper
    from bidi.algorithm import get_display
    _RESHAPER = True
except Exception:  # pragma: no cover
    _RESHAPER = False

HAS_RAQM = features.check("raqm")
def _find_font(names):
    """Windows ships Arabic-capable fonts; no binary font is bundled."""
    roots = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
             Path("/usr/share/fonts/truetype/dejavu"),
             Path(__file__).resolve().parent]
    for name in names:
        for root in roots:
            candidate = root / name
            if candidate.is_file():
                return candidate
    return None


FONT_REGULAR = _find_font(["tahoma.ttf", "arial.ttf", "segoeui.ttf", "times.ttf",
                           "DejaVuSans.ttf", "NotoNaskhArabic[wght].ttf"])
FONT_BOLD = _find_font(["tahomabd.ttf", "arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"]) or FONT_REGULAR


def display_text(text: str) -> str:
    if not text:
        return ""
    if HAS_RAQM:
        return text
    if not _RESHAPER:
        return text
    return get_display(arabic_reshaper.reshape(text))


def _draw_kwargs() -> dict:
    return {"direction": "rtl", "language": "ar"} if HAS_RAQM else {}


def _width(font, line: str) -> int:
    box = font.getbbox(line, **_draw_kwargs())
    return box[2] - box[0]


def wrap(text: str, font, max_width: int) -> list:
    words = text.split()
    lines, cur = [], ""
    for word in words:
        trial = (cur + " " + word).strip()
        if _width(font, trial) <= max_width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def fit(text: str, box, font_path=FONT_REGULAR, min_size=9, margin=0.09):
    """Largest font size whose wrapped lines fit the box. None when nothing fits."""
    x0, y0, x1, y1 = box
    bw = max(8, x1 - x0); bh = max(8, y1 - y0)
    max_w = int(bw * (1 - 2 * margin)); max_h = int(bh * (1 - 2 * margin))
    if max_w < 8 or max_h < 8:
        return None
    shown = display_text(text)
    start = max(min_size, min(int(bh), 120))
    for size in range(start, min_size - 1, -1):
        font = ImageFont.truetype(str(font_path), size)
        lines = wrap(shown, font, max_w)
        if not lines:
            continue
        line_h = int(round(size * 1.16))
        if line_h * len(lines) > max_h:
            continue
        if max(_width(font, line) for line in lines) > max_w:
            continue
        return dict(size=size, font=font, lines=lines, line_h=line_h, shown=shown)
    return None


def draw(img: Image.Image, text: str, box, ink=(20, 20, 20), font_path=FONT_REGULAR, margin=0.09):
    """Draw the Arabic inside the box. Returns the chosen size or None."""
    fitted = fit(text, box, font_path=font_path, margin=margin)
    if not fitted:
        return None
    x0, y0, x1, y1 = box
    draw_ = ImageDraw.Draw(img)
    total_h = fitted["line_h"] * len(fitted["lines"])
    ty = y0 + (y1 - y0 - total_h) / 2.0
    for line in fitted["lines"]:
        w = _width(fitted["font"], line)
        tx = x0 + (x1 - x0 - w) / 2.0
        draw_.text((tx, ty), line, font=fitted["font"], fill=tuple(int(c) for c in ink), **_draw_kwargs())
        ty += fitted["line_h"]
    return fitted["size"]
# ==================== py ====================
"""Offline English to Arabic translation: Argos package on CTranslate2 + SentencePiece."""

import json
import re
import urllib.parse
import urllib.request


# Short manga interjections the machine translator turns into noise. Kept
# deliberately tiny: every entry is a hand written line, not a model output.
INTERJECTIONS = {
    "ah": "آه", "oh": "أوه", "huh": "هاه", "eh": "إيه", "hmm": "همم",
    "hah": "هاه", "ha": "ها", "heh": "هيه", "tch": "تش", "hmph": "همف",
    "gah": "غاه", "argh": "آرغ", "ugh": "أخ", "ouch": "آخ", "wow": "واو",
    "hey": "هي", "what": "ماذا", "no": "لا", "yes": "نعم", "stop": "توقف",
    "wait": "انتظر", "run": "اهرب", "help": "ساعدني", "damn": "تبا",
}

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


ONLINE_URL = ("https://googleapis.com/translate_a/single"
              "?client=gtx&sl=en&tl=ar&dt=t&q=")


class Translator:
    """Online first, exactly like the site; Argos when there is no connection."""

    def __init__(self, intra_threads: int = 0, online: bool = True):
        self.online = bool(online)
        self.mode = "online" if self.online else "offline"
        self.intra_threads = intra_threads
        import ctranslate2
        import sentencepiece as spm

        folder = ensure_argos()
        self.sp = spm.SentencePieceProcessor(model_file=str(folder / "sentencepiece.model"))
        self.tr = ctranslate2.Translator(
            str(folder / "model"), device="cpu", compute_type="auto",
            inter_threads=1, intra_threads=intra_threads,
        )
        self.cache = {}
        self._argos_ready = True

    def _argos(self, text: str):
        if not self._argos_ready:
            return ""
        try:
            src = (text or "").strip()
            pieces = [p for p in _SENT_SPLIT.split(src) if p.strip()] or [src]
            tokens = [self.sp.encode(p, out_type=str) for p in pieces]
            results = self.tr.translate_batch(tokens, beam_size=4, max_decoding_length=256)
            return " ".join(self.sp.decode(r.hypotheses[0]).strip() for r in results).strip()
        except Exception:
            self._argos_ready = False
            return ""

    def _online_translate(self, text: str):
        url = ONLINE_URL + urllib.parse.quote(text[:1800])
        req = urllib.request.Request(url, headers={"User-Agent": "MangaDesk/1.0"})
        with urllib.request.urlopen(req, timeout=8) as res:
            data = json.load(res)
        parts = data[0] if data and isinstance(data[0], list) else []
        out = "".join(p[0] for p in parts if p and p[0])
        if not out.strip():
            raise ValueError("reponse vide")
        return out.strip()

    def translate(self, text: str):
        src = (text or "").strip()
        if not src:
            return ""
        key = src.lower()
        if key in self.cache:
            return self.cache[key]
        plain = re.sub(r"[^a-z' ]", "", key).strip()
        if plain in INTERJECTIONS:
            self.cache[key] = INTERJECTIONS[plain]
            return self.cache[key]
        if self.online:
            try:
                out = self._online_translate(src)
                self.mode = "online"
                self.cache[key] = out
                return out
            except Exception:
                # no connection, or the service refused: fall back, and say so
                self.online = False
                self.mode = "offline"
        out = self._argos(src)
        self.cache[key] = out
        return out

    def translate_many(self, texts):
        return [self.translate(t) for t in texts]
# ==================== py ====================
"""One page: detect text lines, read, translate, erase with LaMa, draw Arabic."""

import re
import time

import cv2
import numpy as np
from PIL import Image


MIN_PAPER = 110.0
MIN_CONF = 0.55
INK_RATIO = 0.62


def luma(rgb):
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def looks_arabic(text):
    if not text or not text.strip():
        return False
    arabic = sum(1 for c in text if "\u0600" <= c <= "\u06ff")
    latin = sum(1 for c in text if c.isascii() and c.isalpha())
    noise = sum(1 for c in text if c in "\\|^~`_<>{[]}")
    letters = arabic + latin
    if not arabic or latin >= 1 or noise > 1:
        return False
    return arabic / letters >= 0.65 if letters else False


def group_lines(lines):
    """Lines that sit on top of each other become one block."""
    blocks = []
    for line in sorted(lines, key=lambda l: l["y0"]):
        h = line["y1"] - line["y0"]
        placed = False
        for block in blocks:
            overlap = min(block["x1"], line["x1"]) - max(block["x0"], line["x0"])
            span = min(block["x1"] - block["x0"], line["x1"] - line["x0"])
            gap = line["y0"] - block["y1"]
            if overlap > 0.05 * max(1.0, span) and gap <= max(10.0, 1.8 * h):
                block["x0"] = min(block["x0"], line["x0"]); block["y0"] = min(block["y0"], line["y0"])
                block["x1"] = max(block["x1"], line["x1"]); block["y1"] = max(block["y1"], line["y1"])
                block["lines"].append(line)
                placed = True
                break
        if not placed:
            blocks.append(dict(x0=line["x0"], y0=line["y0"], x1=line["x1"], y1=line["y1"], lines=[line]))
    return blocks


def translate_page(rgb, engines, log=None):
    lines_det, rec, mt, lama = engines
    report = dict(blocks=[], ms={})
    t0 = time.time()
    scale = 1.0
    work = rgb
    if rgb.shape[0] * rgb.shape[1] < 2600000:
        scale = 2.0
        work = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    lines = lines_det.detect(work)
    if scale != 1.0:
        for line in lines:
            for key in ("x0", "x1"):
                line[key] /= scale
            for key in ("y0", "y1"):
                line[key] /= scale
    report["ms"]["detect"] = round((time.time() - t0) * 1000)
    report["lines"] = len(lines)
    blocks = group_lines(lines)
    report["found"] = len(blocks)
    lum_all = luma(rgb)
    pending = []
    for block in blocks:
        x0, y0 = int(max(0, block["x0"] - 3)), int(max(0, block["y0"] - 3))
        x1, y1 = int(min(rgb.shape[1], block["x1"] + 3)), int(min(rgb.shape[0], block["y1"] + 3))
        paper = float(np.percentile(lum_all[y0:y1, x0:x1], 90))
        item = dict(box=[x0, y0, x1, y1], english="", arabic="", drawn=False, reason="",
                    paper=round(paper, 1), lines=[[round(l["x0"]), round(l["y0"]), round(l["x1"]), round(l["y1"])] for l in block["lines"]])
        report["blocks"].append(item)
        if paper < MIN_PAPER:
            item["reason"] = "pas de papier sous le texte"
            continue
        t = time.time()
        texts, confs = [], []
        for line in block["lines"]:
            lh = line["y1"] - line["y0"]
            lw = line["x1"] - line["x0"]
            cx0 = int(max(0, line["x0"] - 0.06 * lw))
            cx1 = int(min(rgb.shape[1], line["x1"] + 0.06 * lw))
            cy0 = int(max(0, line["y0"] - 0.30 * lh))
            cy1 = int(min(rgb.shape[0], line["y1"] + 0.30 * lh))
            crop = rgb[cy0:cy1, cx0:cx1]
            text, conf = rec.read(crop)
            if text:
                texts.append(text); confs.append(conf)
        report["ms"]["read"] = report["ms"].get("read", 0) + round((time.time() - t) * 1000)
        english = fix_text(" ".join(texts).strip())
        item["english"] = english
        item["conf"] = round(float(np.mean(confs)), 3) if confs else 0.0
        if not english:
            item["reason"] = "texte de la bulle non lu"; continue
        if item["conf"] < MIN_CONF:
            item["reason"] = "lecture trop incertaine"; continue
        t = time.time()
        arabic = mt.translate(english)
        # a laugh or a sound effect that came back in Latin is dropped, not drawn:
        # Ryad's rule keeps sound effects in English, it does not put them in the Arabic
        arabic = re.sub(r"[A-Za-z][A-Za-z'\-\.]*", " ", arabic)
        arabic = " ".join(arabic.split())
        report["ms"]["translate"] = report["ms"].get("translate", 0) + round((time.time() - t) * 1000)
        item["arabic"] = arabic
        if not looks_arabic(arabic):
            item["reason"] = "traduction inutilisable"; continue
        pending.append((block, item, paper))

    out = rgb.copy()
    if pending:
        mask = np.zeros(rgb.shape[:2], np.uint8)
        for block, item, paper in pending:
            # erase the whole lettering area, not just the strokes: LaMa rebuilds
            # thin masks from the surrounding texture and leaves ghosts of letters
            bx0, by0, bx1, by1 = item["box"]
            mask[max(0, by0 - 4):by1 + 4, max(0, bx0 - 4):bx1 + 4] = 255
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2)
        t = time.time()
        out = lama.erase(out, mask, [dict(x0=b["x0"], y0=b["y0"], x1=b["x1"], y1=b["y1"]) for b, _i, _p in pending])
        report["ms"]["erase"] = round((time.time() - t) * 1000)

    image = Image.fromarray(out)
    t = time.time()
    for block, item, paper in pending:
        x0, y0, x1, y1 = item["box"]
        ink_level = float(np.percentile(lum_all[y0:y1, x0:x1], 5))
        size = draw(image, item["arabic"], (x0, y0, x1, y1), ink=(ink_level,) * 3)
        if size is None:
            item["reason"] = "la traduction ne tient pas dans la bulle"
        else:
            item["drawn"] = True
            item["font_size"] = size
    report["ms"]["draw"] = round((time.time() - t) * 1000)
    report["ms"]["total"] = round((time.time() - t0) * 1000)
    report["drawn"] = sum(1 for b in report["blocks"] if b["drawn"])
    report["kept_english"] = sum(1 for b in report["blocks"] if not b["drawn"])
    return np.array(image), report
# ==================== selftest.py ====================
"""Checks that fail loudly: the build must not pass on a broken application."""

import json
import os
import sys


def _check(cond, label, problems):
    if not cond:
        problems.append(label)
    return cond


def run() -> int:
    problems = []
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    for name in ("onnxruntime", "cv2", "numpy", "PIL", "ctranslate2", "sentencepiece",
                 "arabic_reshaper", "bidi", "PySide6"):
        try:
            __import__(name)
        except Exception as exc:  # a missing dependency must fail the build
            problems.append("import %s: %s" % (name, exc))

    
    _check(fit("ما الذي تفعله هنا؟", (0, 0, 220, 140)) is not None, "fit", problems)
    _check(looks_arabic("مرحبا بك"), "looks_arabic accepte", problems)
    _check(not looks_arabic("hello"), "looks_arabic refuse le latin", problems)
    lines = [dict(x0=0, y0=0, x1=100, y1=20), dict(x0=0, y0=24, x1=100, y1=44)]
    _check(len(group_lines(lines)) == 1, "group_lines fusionne", problems)
    _check(len(group_lines([dict(x0=0, y0=0, x1=100, y1=20),
                                     dict(x0=300, y0=0, x1=400, y1=20)])) == 2, "group_lines separe", problems)

    try:
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        window = MainWindow([])
        _check(bool(window.windowTitle()), "titre de fenetre", problems)
        _check(window.centralWidget() is not None, "widget central", problems)
        window.close()
        del app
    except Exception as exc:
        problems.append("fenetre: %s" % (exc,))

    if problems:
        print("SELFTEST ECHEC")
        for p in problems:
            print("  -", p)
        return 1
    print("SELFTEST OK")
    return 0


def run_pipeline(page, out) -> int:
    import cv2
    import numpy as np


    page = page or os.environ.get("MANGADESK_TEST_PAGE")
    if not page or not os.path.isfile(page):
        print("PIPELINE ECHEC: pas de page de test (%r)" % (page,))
        return 1
    if not ready():
        print("PIPELINE ECHEC: modeles manquants: %s" % ([m["id"] for m in missing()],))
        return 1

    engines = (
        LineDetector(path_for("lines")),
        Recognizer(path_for("rec"), path_for("dict")),
        Translator(),
        Inpainter(path_for("lama")),
    )
    rgb = cv2.cvtColor(cv2.imread(page), cv2.COLOR_BGR2RGB)
    result, report = translate_page(rgb, engines)
    if out:
        cv2.imwrite(out, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
    print(json.dumps({k: v for k, v in report.items() if k != "blocks"}, ensure_ascii=False))
    for block in report["blocks"]:
        print(" ", repr(block.get("english"))[:60], "->", repr(block.get("arabic"))[:40],
              block["drawn"], block.get("reason"))
    if not report.get("drawn"):
        print("PIPELINE ECHEC: aucune bulle dessinee")
        return 1
    print("PIPELINE OK: %d bulle(s) dessinee(s)" % report["drawn"])
    return 0
# ==================== app.py ====================
"""Fenetre de l'application: une vraie fenetre Windows, pas une page web."""

import os
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image
try:  # the window needs Qt; the pipeline and its tests do not
    from PySide6.QtCore import QObject, Qt, QThread, Signal
    from PySide6.QtGui import QAction, QImage, QPixmap
    from PySide6.QtWidgets import (
        QApplication, QFileDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
        QMainWindow, QMessageBox, QProgressBar, QPushButton, QSplitter, QVBoxLayout, QWidget,
    )
    QT_READY = True
except Exception:  # pragma: no cover
    QT_READY = False

if not QT_READY:  # stand-ins so the pipeline stays importable without Qt
    class _Stub:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PySide6 est absent : la fenetre ne peut pas s'ouvrir")

    class _Signal:
        def __init__(self, *args, **kwargs):
            pass

        def connect(self, *args, **kwargs):
            pass

        def emit(self, *args, **kwargs):
            pass

    QObject = _Stub
    QMainWindow = _Stub
    QThread = _Stub
    Signal = _Signal


IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
STATUS = {0: "en attente", 1: "en cours", 2: "traduite", 3: "refusee", 4: "erreur"}


class Engine:
    """Heavy models, loaded once, in the worker thread."""

    def __init__(self):
        self.loaded = False
        self.lines_det = self.rec = self.mt = self.lama = None

    def load(self, progress=None):
        if self.loaded:
            return
        missing = missing()
        if missing:
            ensure(progress)
        self.lines_det = LineDetector(path_for("lines"))
        self.rec = Recognizer(path_for("rec"), path_for("dict"))
        self.mt = Translator()
        self.lama = Inpainter(path_for("lama"))
        self.loaded = True

    def engines(self):
        return (self.lines_det, self.rec, self.mt, self.lama)


def human_error() -> str:
    """Un message qu'une personne peut utiliser, pas une trace."""
    exc = sys.exc_info()[1]
    text = str(exc) or exc.__class__.__name__
    if isinstance(exc, (IOError, OSError, urllib.error.URLError)):
        return (
            "Le telechargement des modeles n'a pas abouti.\n\n%s\n\n"
            "Verifie ta connexion, puis relance la traduction : ce qui a deja ete "
            "telecharge est garde et reprendra ou il s'est arrete." % text
        )
    return "La traduction s'est arretee.\n\n%s : %s" % (exc.__class__.__name__, text)


class Worker(QObject):
    progress = Signal(int, str)
    page_done = Signal(int, dict, str)
    finished = Signal()
    failed = Signal(str)

    def __init__(self, paths, outdir, engine):
        super().__init__()
        self.paths = paths
        self.outdir = Path(outdir)
        self.engine = engine

    def run(self):
        try:
            self.progress.emit(2, "Chargement des modeles...")
            self.engine.load(lambda m, done: self.progress.emit(2, "%s : %d Mo" % (m["label"], done // 1048576)))
            self.progress.emit(4, "Modeles charges.")
            for index, path in enumerate(self.paths):
                self.progress.emit(int(4 + 96 * index / max(1, len(self.paths))), "Page %d/%d" % (index + 1, len(self.paths)))
                try:
                    rgb = np.array(Image.open(path).convert("RGB"))
                    result, report = translate_page(rgb, self.engine.engines())
                    out = self.outdir / ("%s-ar.png" % Path(path).stem)
                    Image.fromarray(result).save(out)
                    self.page_done.emit(index, report, str(out))
                except Exception as exc:  # one broken page must not stop the chapter
                    self.page_done.emit(index, {"error": str(exc), "drawn": 0, "blocks": []}, "")
            self.progress.emit(100, "Termine.")
            self.finished.emit()
        except Exception:
            # the log keeps the traceback; the window gets a sentence he can act on
            traceback.print_exc()
            self.failed.emit(human_error())


class MainWindow(QMainWindow):
    def __init__(self, paths=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Traducteur Manga Arabe - version locale")
        self.resize(1120, 760)
        self.paths = []
        self.results = {}
        self.engine = Engine()
        self.thread = None
        self.worker = None

        central = QWidget()
        layout = QVBoxLayout(central)
        bar = QHBoxLayout()
        self.btn_open = QPushButton("Ouvrir un dossier")
        self.btn_files = QPushButton("Ouvrir des images")
        self.btn_run = QPushButton("Traduire")
        self.btn_run.setEnabled(False)
        self.btn_pdf = QPushButton("Exporter en PDF")
        self.btn_pdf.setEnabled(False)
        for button in (self.btn_open, self.btn_files, self.btn_run, self.btn_pdf):
            bar.addWidget(button)
        bar.addStretch(1)
        layout.addLayout(bar)

        split = QSplitter(Qt.Horizontal)
        self.list = QListWidget()
        self.list.setMinimumWidth(260)
        self.view = QLabel("Ouvre un dossier de chapitre pour commencer.")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(480, 400)
        self.view.setStyleSheet("background:#101318;color:#8e98ac;")
        split.addWidget(self.list)
        split.addWidget(self.view)
        split.setSizes([300, 820])
        layout.addWidget(split, 1)

        self.bar = QProgressBar()
        self.bar.setValue(0)
        self.status = QLabel("Pret.")
        self.mode_label = QLabel("")
        self.mode_label.setStyleSheet("color:#e5a33d;")
        bottom = QHBoxLayout()
        bottom.addWidget(self.status, 1)
        bottom.addWidget(self.mode_label)
        bottom.addWidget(self.bar)
        layout.addLayout(bottom)
        self.setCentralWidget(central)

        self.btn_open.clicked.connect(self.open_folder)
        self.btn_files.clicked.connect(self.open_files)
        self.btn_run.clicked.connect(self.start)
        self.btn_pdf.clicked.connect(self.export_pdf)
        self.list.currentRowChanged.connect(self.show_page)
        if paths:
            self.add_paths([Path(p) for p in paths])

    def add_paths(self, items):
        files = []
        for item in items:
            item = Path(item)
            if item.is_dir():
                files.extend(sorted(p for p in item.iterdir() if p.suffix.lower() in IMAGE_EXT))
            elif item.suffix.lower() in IMAGE_EXT:
                files.append(item)
        self.paths = [str(p) for p in files]
        self.list.clear()
        self.results.clear()
        for path in self.paths:
            self.list.addItem(QListWidgetItem("%s  -  %s" % (Path(path).name, STATUS[0])))
        self.btn_run.setEnabled(bool(self.paths))
        self.status.setText("%d page(s) chargee(s)." % len(self.paths))
        if self.paths:
            self.list.setCurrentRow(0)

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Dossier du chapitre")
        if folder:
            self.add_paths([Path(folder)])

    def open_files(self):
        names, _ = QFileDialog.getOpenFileNames(self, "Images", "", "Images (*.jpg *.jpeg *.png *.webp *.bmp)")
        if names:
            self.add_paths([Path(n) for n in names])

    def show_page(self, row):
        if row < 0 or row >= len(self.paths):
            return
        path = self.results.get(row, (None, self.paths[row]))[1]
        if path and Path(path).is_file():
            pix = QPixmap(path)
            if not pix.isNull():
                self.view.setPixmap(pix.scaled(self.view.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def start(self):
        if not self.paths or self.thread:
            return
        outdir = Path(self.paths[0]).parent / "traduit"
        outdir.mkdir(exist_ok=True)
        self.thread = QThread()
        self.worker = Worker(self.paths, outdir, self.engine)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.on_progress)
        self.worker.page_done.connect(self.on_page)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self.on_finished)
        self.btn_run.setEnabled(False)
        self.thread.start()

    def on_progress(self, value, text):
        self.bar.setValue(value)
        self.status.setText(text)

    def on_page(self, index, report, out):
        self.results[index] = (report, out)
        label = "%s  -  %s" % (Path(self.paths[index]).name,
                              "traduite (%d bulles)" % report.get("drawn", 0) if report.get("drawn") else
                              ("erreur" if report.get("error") else "refusee"))
        item = self.list.item(index)
        if item:
            item.setText(label)
        if index == self.list.currentRow() and out:
            self.show_page(index)

    def on_failed(self, message):
        QMessageBox.critical(self, "Erreur", message)
        self.status.setText("Erreur.")
        self.stop_thread()

    def show_mode(self):
        """Ryad must know when the quality drops, not discover it."""
        mode = getattr(getattr(self.engine, "mt", None), "mode", "offline")
        if mode == "offline":
            self.mode_label.setText("hors ligne, traduction approximative")
        else:
            self.mode_label.setText("traduction en ligne")

    def on_finished(self):
        self.show_mode()
        self.status.setText("Termine.")
        self.bar.setValue(100)
        self.btn_run.setEnabled(True)
        self.btn_pdf.setEnabled(True)
        self.stop_thread()

    def stop_thread(self):
        if self.thread:
            self.thread.quit()
            self.thread.wait(3000)
            self.thread = None

    def export_pdf(self):
        outs = [self.results[i][1] for i in sorted(self.results) if self.results[i][1]]
        if not outs:
            return
        target, _ = QFileDialog.getSaveFileName(self, "Exporter le chapitre", "chapitre-ar.pdf", "PDF (*.pdf)")
        if not target:
            return
        images = [Image.open(p).convert("RGB") for p in outs]
        images[0].save(target, save_all=True, append_images=images[1:])
        self.status.setText("PDF ecrit : %s" % target)


def run_app(paths=None) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(paths)
    window.show()
    return app.exec()

"""Entry point: window by default, --selftest and --pipeline-selftest for the build."""

import argparse
import json
import os
import sys


def main(argv=None) -> int:
    # Windows consoles are not UTF-8 by default: printing the Arabic result would
    # raise UnicodeEncodeError and fail the build on a pipeline that actually worked.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = argparse.ArgumentParser(prog="mangadesk")
    parser.add_argument("--selftest", action="store_true", help="verifie l'application hors ecran")
    parser.add_argument("--pipeline-selftest", action="store_true", help="traduit une page de test")
    parser.add_argument("--download-selftest", action="store_true", help="coupe un telechargement et verifie la reprise")
    parser.add_argument("--page", help="image a traduire pour --pipeline-selftest")
    parser.add_argument("--out", help="image de sortie")
    parser.add_argument("paths", nargs="*", help="dossier ou images a ouvrir")
    args = parser.parse_args(argv)

    if args.selftest:
        # selftest is in this same file
        return run()
    if args.download_selftest:
        return download_selftest()
    if args.pipeline_selftest:
        # selftest is in this same file_pipeline
        return run_pipeline(args.page, args.out)

    # the window is in this same file
    return run_app(args.paths)


if __name__ == "__main__":
    sys.exit(main())

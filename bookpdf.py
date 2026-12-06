"""BookPDF Pro • 中文扫描书高清小体积压缩、OCR检索和书签工具。运行 python bookpdf.py -h"""

from pathlib import Path
import argparse
import base64
import csv
import hashlib
import json
import os
import re
import sys
import shutil
import tempfile
import zipfile
import zlib
from multiprocessing import Pool, freeze_support

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import fitz
import numpy as np
import cv2
from PIL import Image, ImageOps

cv2.setNumThreads(1)

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CACHE_VERSION = "v2"

def _safe_print(msg, **kwargs):
    try:
        print(msg, **kwargs)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        safe = str(msg).encode(enc, errors="replace").decode(enc, errors="replace")
        print(safe, **kwargs)


def natural(path):
    return [
        int(s) if s.isdecimal() else s.casefold() for s in re.split(r"(\d+)", str(path))
    ]


def inputs(paths):
    seen = set()
    for arg in paths:
        p = Path(arg).resolve()
        candidates = sorted(p.rglob("*"), key=natural) if p.is_dir() else [p]
        for item in candidates:
            if item.is_dir() or "__MACOSX" in item.parts or item.name.startswith("._"):
                continue
            if re.fullmatch(r"\.z\d+", item.suffix, re.I):
                item = item.with_suffix(".zip")
            if item.suffix.lower() in EXT | {".zip", ".pdf"} and item not in seen:
                seen.add(item)
                yield item


def volumes(p):
    parts = sorted(
        [
            x
            for x in p.parent.iterdir()
            if x.stem == p.stem and re.fullmatch(r"\.z\d+", x.suffix, re.I)
        ],
        key=natural,
    )
    if [int(x.suffix[2:]) for x in parts] != list(range(1, len(parts) + 1)):
        raise ValueError("ZIP 分卷不连续")
    return parts + [p]


def unpack(p, folder):
    # 标准跨盘 ZIP 的目录记录使用相对于各卷起点的偏移。
    parts = volumes(p)
    offsets = []
    with tempfile.TemporaryFile() as joined:
        if len(parts) > 1:
            for part in parts:
                offsets.append(joined.tell())
                with part.open("rb") as src:
                    shutil.copyfileobj(src, joined)
        with zipfile.ZipFile(joined if offsets else p) as z:
            files = z.infolist()
            if offsets:
                # zipfile 对普通 ZIP 自动补前缀偏移。跨盘时改用各卷实际起点。
                for f in files:
                    f.header_offset += offsets[f.volume] - offsets[-1]
                end = z.start_dir
                for f in sorted(files, key=lambda f: f.header_offset, reverse=True):
                    f._end_offset = end
                    end = f.header_offset
            for k, f in enumerate(sorted(files, key=lambda f: natural(f.filename))):
                name = Path(f.filename.replace("\\", "/"))
                if (
                    name.suffix.lower() not in EXT
                    or "__MACOSX" in name.parts
                    or name.name.startswith("._")
                ):
                    continue
                dst = folder / f"{k}{name.suffix}"
                # 使用自生成文件名，完整读取以校验 CRC。
                if not dst.exists():
                    tmp = dst.with_suffix(".part")
                    with z.open(f) as src, tmp.open("wb") as out:
                        shutil.copyfileobj(src, out)
                    tmp.replace(dst)
                yield dst, p.name + "/" + f.filename


def jpeg(a, q):
    return cv2.imencode(
        ".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, int(q), cv2.IMWRITE_JPEG_OPTIMIZE, 1]
    )[1].tobytes()


def gentle_whiten_gray(gray):
    """纸底净白 + 柔和色阶拉伸，完整保留文字灰阶抗锯齿，不发粗不粘连。"""
    h, w = gray.shape
    small = cv2.resize(
        gray, (max(1, w // 3), max(1, h // 3)), interpolation=cv2.INTER_AREA
    )
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((23, 23), np.uint8))
    bg_full = cv2.resize(
        np.maximum(bg, 180), (w, h), interpolation=cv2.INTER_LINEAR
    )
    norm = cv2.divide(gray, bg_full, scale=255)
    p_low = float(np.percentile(norm, 0.3))
    black_pt = min(45.0, max(0.0, p_low * 0.6))
    white_pt = 236.0
    scale = 255.0 / max(1.0, white_pt - black_pt)
    return np.clip((norm.astype(np.float32) - black_pt) * scale, 0, 255).astype(
        np.uint8
    )


def gentle_whiten_color(bgr):
    """彩色页轻度背景净白（仅对高亮度低饱和纸底提亮，保护印章/彩图色彩）。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    # 纸底判定：低饱和度且高亮
    paper_mask = (s_ch < 28) & (v_ch > 218)
    if np.mean(paper_mask) < 0.35:
        return bgr
    out = bgr.copy()
    # 平滑过渡：对纸底像素向纯白靠拢
    v_f = v_ch.astype(np.float32)
    alpha = np.clip((v_f - 218.0) / (242.0 - 218.0), 0.0, 1.0) * (s_ch < 28)
    for c in range(3):
        ch = out[:, :, c].astype(np.float32)
        out[:, :, c] = np.clip(ch + (255.0 - ch) * alpha, 0, 255).astype(np.uint8)
    return out


def cap_resolution(img, rect, max_dpi):
    """仅对超过目标 DPI 的超大图像（如手机拍照原图）执行高质量抗锯齿缩小，绝不放大。"""
    if max_dpi <= 0:
        return img
    h, w = img.shape[:2]
    target_w = int(round(max_dpi * rect.width / 72.0))
    target_h = int(round(max_dpi * rect.height / 72.0))
    if w <= target_w * 1.08 and h <= target_h * 1.08:
        return img
    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def pack_gray_bpc(gray, bpc):
    """将 8-bit 灰度图量化并打包为标准 PDF 4-bit (16级) 或 2-bit (4级) 行字节对齐流。"""
    h, w = gray.shape
    if bpc == 4:
        q = np.round(gray.astype(np.float32) * (15.0 / 255.0)).astype(np.uint8)
        if w % 2:
            q = np.pad(q, ((0, 0), (0, 1)), constant_values=15)
        packed = ((q[:, 0::2] << 4) | q[:, 1::2]).tobytes()
    elif bpc == 2:
        # 先做轻度伽马加深极浅笔画，再量化为 4 级灰阶，保留边缘抗锯齿
        g_adj = np.power(gray.astype(np.float32) / 255.0, 1.15) * 255.0
        q = np.digitize(g_adj, [92.0, 172.0, 232.0]).astype(np.uint8)
        pad_w = (4 - w % 4) % 4
        if pad_w:
            q = np.pad(q, ((0, 0), (0, pad_w)), constant_values=3)
        packed = (
            (q[:, 0::4] << 6)
            | (q[:, 1::4] << 4)
            | (q[:, 2::4] << 2)
            | q[:, 3::4]
        ).tobytes()
    else:
        raise ValueError(f"不支持的灰阶位深: {bpc}")
    return packed, w, h


def insert_flate_gray(p, r, gray, bpc):
    """写入标准 PDF 4-bit / 2-bit 无损 Flate 灰阶图像，零 JPEG 振铃噪点。"""
    packed, w, h = pack_gray_bpc(gray, bpc)
    data = zlib.compress(packed, level=9)
    d = p.parent
    ref = d.get_new_xref()
    d.update_object(
        ref,
        f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /BitsPerComponent {bpc} /ColorSpace /DeviceGray >>",
    )
    d.update_stream(ref, data, compress=False)
    d.xref_set_key(ref, "Filter", "/FlateDecode")
    p.insert_image(r, xref=ref, keep_proportion=False)


def fax(p, r, white):
    h, w = white.shape
    packed = np.packbits(white, axis=1).tobytes()
    m = fitz.mupdf
    data = m.fz_buffer_extract(
        m.fz_compress_ccitt_fax_g4(m.python_buffer_data(packed), w, h, (w + 7) // 8)
    )
    d = p.parent
    ref = d.get_new_xref()
    d.update_object(
        ref,
        f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /BitsPerComponent 1 /ColorSpace /DeviceGray >>",
    )
    d.update_stream(ref, data, compress=False)
    d.xref_set_key(ref, "Filter", "/CCITTFaxDecode")
    d.xref_set_key(ref, "DecodeParms", f"<< /K -1 /Columns {w} /Rows {h} >>")
    p.insert_image(r, xref=ref, keep_proportion=False)


def detect_photo_patches(low, h, w):
    """检测灰度页中的照片、印章网点或密集插图区域。"""
    H, W = low.shape
    k = max(6, W // 55)
    mask = (cv2.blur((low < 223).astype("float32"), (k, k)) > 0.79).astype("uint8")
    edge = cv2.morphologyEx(
        (low < 234).astype("uint8"), cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8)
    )
    for x, y, b, c, n in cv2.connectedComponentsWithStats(edge)[2][1:]:
        if b > 0.14 * W and c > 0.065 * H:
            mask[y : y + c, x : x + b] = 1
    mask = cv2.dilate(mask, np.ones((k, k), np.uint8))
    patches = []
    for x, y, b, c, n in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if n < 3 * k * k:
            continue
        l = round(x * w / W)
        t = round(y * h / H)
        u = round((x + b) * w / W)
        v = round((y + c) * h / H)
        patches.append((l, t, u, v))
    return patches


def encode(p, r, a, mode, dpi, quality=80, whiten=True):
    """
    高画质小体积编码器：
    - hq / auto: 默认推荐。白底正文用 4-bit (16级) 无损 Flate 灰阶（抗锯齿极清晰且体积极小），
                 彩页自动保彩，图文混合页对照片区域保留 8-bit 灰阶 JPEG。
    - compact:   轻量柔灰。白底正文用 2-bit (4级) 无损 Flate 灰阶，保留抗锯齿且体积接近黑白。
    - gray:      净白 8-bit 灰阶 JPEG（去除过度锐化，彩页仍自动保彩）。
    - color:     强制保彩 JPEG（支持轻度纸底净白）。
    - bw:        优化纯黑白 CCITT G4（修复发粗阈值，适合纯文字极小体积归档）。
    """
    if mode == "auto":
        mode = "hq"

    # 先按目标 DPI 限制过大分辨率（纯黑白模式除外，其自身按 DPI 处理）
    if mode != "bw":
        a = cap_resolution(a, r, dpi)

    h, w = a.shape[:2]
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(
        a, (max(1, w // 3), max(1, h // 3)), interpolation=cv2.INTER_AREA
    )
    is_color = bool(np.mean(np.ptp(small, axis=2) > 52) > 0.001)

    # 彩色页或强制彩图模式
    if mode == "color" or is_color:
        img_out = gentle_whiten_color(a) if whiten else a
        p.insert_image(r, stream=jpeg(img_out, quality), keep_proportion=False)
        return "彩图"

    # 深底/整页照片/强制灰阶 JPEG
    if mode == "gray" or np.mean(g < 225) > 0.42:
        g_out = gentle_whiten_gray(g) if (whiten and np.mean(g < 225) <= 0.42) else g
        p.insert_image(r, stream=jpeg(g_out, quality), keep_proportion=False)
        return "灰度JPEG"

    # 高清柔灰 (4-bit Flate) 或 轻量柔灰 (2-bit Flate)
    if mode in ("hq", "compact"):
        bpc = 4 if mode == "hq" else 2
        g_clean = gentle_whiten_gray(g) if whiten else g
        low = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        patches = detect_photo_patches(low, h, w) if mode == "hq" else []
        if patches:
            # 照片区域在底图置白，上面覆盖 8-bit 灰阶 JPEG，兼顾清晰照片与锐利文字
            base = g_clean.copy()
            for l, t, u, v in patches:
                base[t:v, l:u] = 255
            insert_flate_gray(p, r, base, bpc)
            for l, t, u, v in patches:
                q = fitz.Rect(
                    r.x0 + l * r.width / w,
                    r.y0 + t * r.height / h,
                    r.x0 + u * r.width / w,
                    r.y0 + v * r.height / h,
                )
                p.insert_image(
                    q, stream=jpeg(g[t:v, l:u], max(quality, 82)), keep_proportion=False
                )
            return "高清图文混合"
        insert_flate_gray(p, r, g_clean, bpc)
        return "高清柔灰" if bpc == 4 else "轻量柔灰"

    # 优化纯黑白 CCITT G4 模式（较克制的局部自适应阈值，避免笔画发粗粘连）
    g_clean = gentle_whiten_gray(g)
    factor = max(1.0, min(2.5, dpi * r.width / (72.0 * w)))
    if factor > 1.15:
        up = cv2.resize(
            g_clean, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC
        )
    else:
        up = g_clean
    # 采用自适应局部均值阈值（克制偏移 C=18，减少边缘误判黑点）
    block = max(15, (min(up.shape[:2]) // 45) | 1)
    bw_img = cv2.adaptiveThreshold(
        up, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 18
    )
    white = bw_img >= 128
    fax(p, r, white)
    return "优化黑白"


def stream(d, content):
    x = d.get_new_xref()
    d.update_object(x, "<<>>")
    d.update_stream(x, content)
    return x


def unicode_map(d):
    # 显式映射 Unicode BMP，保留中文标点、数字和字母
    lines = [
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap",
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
        "/CMapName /ScanUnicode def /CMapType 2 def",
        "1 begincodespacerange <0000> <FFFF> endcodespacerange",
    ]
    for start in range(0, 256, 64):
        lines.append("64 beginbfrange")
        for k in range(start, start + 64):
            lines.append(f"<{k:02X}00> <{k:02X}FF> <{k:02X}00>")
        lines.append("endbfrange")
    lines.append("endcmap CMapName currentdict /CMap defineresource pop end end")
    return stream(d, "\n".join(lines).encode())


def obj(d, s):
    x = d.get_new_xref()
    d.update_object(x, "<<" + s + ">>")
    return x


def font(d):
    file = stream(
        d,
        base64.b64decode(
            b"AAEAAAAKAIAAAwAgT1MvMkEXQ0wAAAEoAAAAYGNtYXAADABzAAABkAAAADRnbHlmAAAAAAAAAcwAAAABaGVhZC2LrCAAAACsAAAANmhoZWEDhgMiAAAA5AAAACRobXR4A+gAAAAAAYgAAAAGbG9jYQAAAAAAAAHEAAAABm1heHAAAwACAAABCAAAACBuYW1lGZ8ZNAAAAdAAAABycG9zdG1nc80AAAJEAAAALAABAAAAAQAAq0uc7l8PPPUAAwPoAAAAAOc6taAAAAAA5zq1oAAAAAAAAAAAAAAAAwACAAAAAAAAAAEAAAOE/zgAAAPoAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAEAAAACAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAwPoAZAABQAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAPz8/PwAAACAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAD6AAAAAAAAAAAAAIAAAADAAAAFAADAAEAAAAUAAQAIAAAAAQABAABAAAAIP//AAAAIP///+EAAQAAAAAAAAAAAAAAAAAAAAAAAAAEADYAAQAAAAAAAQANAAAAAQAAAAAAAgAHAA0AAwABBAkAAQAaABQAAwABBAkAAgAOAC5HbHlwaExlc3NGb250UmVndWxhcgBHAGwAeQBwAGgATABlAHMAcwBGAG8AbgB0AFIAZQBnAHUAbABhAHIAAAACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAECBWJsYW5r"
        ),
    )
    desc = obj(
        d,
        f"/Type /FontDescriptor /FontName /GlyphLessFont /Flags 4 /FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 900 /Descent -200 /CapHeight 700 /StemV 80 /FontFile2 {file} 0 R",
    )
    gid = stream(d, b"\0\1" * 65536)
    sub = obj(
        d,
        f"/Type /Font /Subtype /CIDFontType2 /BaseFont /GlyphLessFont /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /FontDescriptor {desc} 0 R /DW 1000 /W [32 126 500] /CIDToGIDMap {gid} 0 R",
    )
    return obj(
        d,
        f"/Type /Font /Subtype /Type0 /BaseFont /GlyphLessFont /Encoding /Identity-H /DescendantFonts [{sub} 0 R] /ToUnicode {unicode_map(d)} 0 R",
    )


def width(t):
    return sum(0.5 if 32 <= ord(c) <= 126 else 1 for c in t)


def write(p, rows, ref):
    if not rows:
        return
    d = p.parent
    res = int(d.xref_get_key(p.xref, "Resources")[1].split()[0])
    d.xref_set_key(res, "Font", f"<< /OCR {ref} 0 R >>")
    cmds = ["q BT /OCR 1 Tf 3 Tr"]
    for box, t, s in rows:
        if not t:
            continue
        A, B, C, D = np.array(box)
        if np.linalg.norm(D - A) > 1.7 * np.linalg.norm(B - A) and len(t) > 1:
            A, B, C, D = B, C, D, A
        u = (B - A + C - D) / 2 / max(0.5, width(t))
        down = (D - A + C - B) / 2
        v = down * 0.9
        pos = (A + D) / 2 + down * 0.31
        mat = [u[0], -u[1], -v[0], v[1], pos[0], p.rect.height - pos[1]]
        cmds.append(
            " ".join(f"{z:.5f}" for z in mat)
            + " Tm <"
            + t.encode("utf-16-be").hex()
            + "> Tj"
        )
    p.set_contents(
        stream(d, p.read_contents() + b"\n" + "\n".join(cmds + ["ET Q"]).encode())
    )


_engine = None
_pdf_cache = (None, None)


def _get_src_pdf(path):
    global _pdf_cache
    key = str(path)
    if _pdf_cache[0] != key:
        if _pdf_cache[1] is not None:
            try:
                _pdf_cache[1].close()
            except Exception:
                pass
        _pdf_cache = (key, fitz.open(path))
    return _pdf_cache[1]


def recognize(a, r):
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _engine = RapidOCR(
            intra_op_num_threads=1,
            inter_op_num_threads=1,
            det_limit_type="max",
            det_limit_side_len=1440,
            use_cls=False,
        )
    ratio = min(1.0, 2100.0 / max(a.shape[:2]))
    if ratio < 1.0:
        a = cv2.resize(a, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    result, _ = _engine(a)
    return [
        [
            (
                np.array(b) * [r.width / a.shape[1], r.height / a.shape[0]]
                + [r.x0, r.y0]
            ).tolist(),
            t,
            float(c),
        ]
        for b, t, c in result or []
    ]


def process(job):
    path, index, stem, mode, dpi, mm, redo, quality, whiten, do_ocr = job
    info = stem.with_suffix(".json")
    if info.exists():
        return
    if path.suffix.lower() == ".pdf":
        src = _get_src_pdf(path)
        q = src[index]
        if q.get_text().strip() and not redo:
            info.write_text('["keep",false,[]]', encoding="utf8")
            return
        page = q.rect
        imgs = q.get_images(full=True)
        single = (
            len(imgs) == 1
            and not imgs[0][1]
            and not q.rotation
            and not q.get_drawings()
            and not redo
        )
        if single:
            places = q.get_image_rects(imgs[0][0], transform=True)
            single = (
                len(places) == 1
                and places[0][1].b == places[0][1].c == 0
                and places[0][1].a > 0
                and places[0][1].d > 0
            )
        if single:
            r = places[0][0]
            pix = fitz.Pixmap(src, imgs[0][0])
            if pix.colorspace is None or pix.colorspace.n != 3:
                pix = fitz.Pixmap(fitz.csRGB, pix)
        else:
            r = page
            z = min(dpi / 72.0, 4500.0 / max(r.width, r.height))
            pix = q.get_pixmap(matrix=fitz.Matrix(z, z))
        a = cv2.cvtColor(
            np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n),
            cv2.COLOR_RGB2BGR,
        )
    else:
        with Image.open(path) as im:
            im.seek(index)
            rgba = ImageOps.exif_transpose(im).convert("RGBA")
            bg = Image.new("RGB", rgba.size, "white")
            bg.paste(rgba, mask=rgba.getchannel("A"))
            a = cv2.cvtColor(np.asarray(bg), cv2.COLOR_RGB2BGR)
        w = mm * 72.0 / 25.4
        page = r = fitz.Rect(0, 0, w, w * a.shape[0] / a.shape[1])

    rows = recognize(a, r) if do_ocr else []
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    mid = g[int(0.03 * h) : int(0.97 * h) + 1, int(0.03 * w) : int(0.97 * w) + 1]
    blank = bool(
        not rows and mid.mean() > 210 and (mid < 190).mean() < 0.0012 and mid.std() < 5
    )
    with fitz.open() as d:
        p = d.new_page(width=page.width, height=page.height)
        kind = encode(p, r, a, mode, dpi, quality=quality, whiten=whiten)
        d.save(stem.with_suffix(".pdf"))
    tmp = info.with_suffix(".tmp")
    tmp.write_text(json.dumps([kind, blank, rows], ensure_ascii=False), encoding="utf8")
    tmp.replace(info)


def table(path, header, records):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(records)


class CancelledError(RuntimeError):
    """用户主动取消处理任务。"""


def build(args, progress_cb=None, cancel_event=None, log_cb=None):
    def log(msg):
        if log_cb:
            log_cb(msg)
        else:
            _safe_print(msg)

    cache = Path(args.cache or str(args.output) + ".cache").resolve()
    jobs = []
    sources = []
    old = []
    quality = getattr(args, "quality", 80)
    whiten = not getattr(args, "no_whiten", False)
    do_ocr = not getattr(args, "no_ocr", False)

    for path in inputs(args.inputs):
        if cancel_event and cancel_event.is_set():
            raise CancelledError("任务已取消")
        if path.is_relative_to(cache) or path == args.output.resolve():
            continue
        zipped = path.suffix.lower() == ".zip"
        signature = [
            (str(p), p.stat().st_size, p.stat().st_mtime_ns)
            for p in (volumes(path) if zipped else [path])
        ]
        opts = (
            args.mode,
            args.dpi,
            args.width,
            args.redo,
            quality,
            whiten,
            do_ocr,
        )
        key = hashlib.sha256(
            repr((signature, opts, CACHE_VERSION)).encode()
        ).hexdigest()[:24]
        folder = cache / key
        folder.mkdir(parents=True, exist_ok=True)
        for k, (src, label) in enumerate(
            unpack(path, folder) if zipped else [(path, path.name)]
        ):
            if src.suffix.lower() == ".pdf":
                with fitz.open(src) as d_src:
                    count = len(d_src)
                    old.extend(
                        [l, t, len(jobs) + n] for l, t, n in d_src.get_toc() if n > 0
                    )
            else:
                with Image.open(src) as im:
                    count = getattr(im, "n_frames", 1)
            for j in range(count):
                jobs.append((src, j, folder / f"page-{k}-{j}", *opts))
                sources.append(label)

    if not jobs:
        raise ValueError("未找到图片或 PDF 文件")

    total = len(jobs)
    log(f"共识别到 {total} 页，开始处理（模式: {args.mode}, DPI: {args.dpi}, OCR: {'开启' if do_ocr else '关闭'}）...")

    workers = max(1, int(args.workers))
    if workers == 1:
        for n, job in enumerate(jobs, 1):
            if cancel_event and cancel_event.is_set():
                raise CancelledError("任务已取消")
            process(job)
            if progress_cb:
                progress_cb(n, total)
            else:
                print(f"\r{n}/{total}", end="", flush=True)
    else:
        pool = Pool(workers)
        try:
            for n, _ in enumerate(pool.imap_unordered(process, jobs), 1):
                if cancel_event and cancel_event.is_set():
                    pool.terminate()
                    raise CancelledError("任务已取消")
                if progress_cb:
                    progress_cb(n, total)
                else:
                    print(f"\r{n}/{total}", end="", flush=True)
            pool.close()
        finally:
            pool.join()

    if not progress_cb:
        print()

    d = fitz.open()
    opened_sources = {}
    try:
        ref = font(d)
        audit = []
        mapping = {}
        for i, (src, j, stem, *_) in enumerate(jobs, 1):
            if cancel_event and cancel_event.is_set():
                raise CancelledError("任务已取消")
            kind, blank, rows = json.loads(
                stem.with_suffix(".json").read_text(encoding="utf8")
            )
            if blank and args.drop_blank and kind != "彩图":
                dest = cache / "blanks"
                dest.mkdir(exist_ok=True)
                if src.suffix.lower() == ".pdf":
                    if src not in opened_sources:
                        opened_sources[src] = fitz.open(src)
                    with fitz.open() as one:
                        one.insert_pdf(opened_sources[src], from_page=j, to_page=j)
                        one.save(dest / f"{i:05}.pdf")
                else:
                    with Image.open(src) as im:
                        if getattr(im, "n_frames", 1) > 1:
                            im.seek(j)
                            im.save(dest / f"{i:05}.png")
                        else:
                            shutil.copyfile(src, dest / f"{i:05}{src.suffix}")
                audit.append([i, sources[i - 1], j + 1, "", "已导出空白页", 0, ""])
                continue
            if kind == "keep":
                if src not in opened_sources:
                    opened_sources[src] = fitz.open(src)
                d.insert_pdf(opened_sources[src], from_page=j, to_page=j, links=False)
            else:
                with fitz.open(stem.with_suffix(".pdf")) as one:
                    d.insert_pdf(one)
                if rows:
                    write(d[-1], rows, ref)
            mapping[i] = len(d)
            audit.append(
                [
                    i,
                    sources[i - 1],
                    j + 1,
                    len(d),
                    kind,
                    len(d[-1].get_text().strip()),
                    round(min(z[2] for z in rows), 3) if rows else "",
                ]
            )
        table(
            args.output.with_suffix(".pages.csv"),
            ["序号", "来源", "源页", "PDF页", "模式", "字符数", "最低行置信度"],
            audit,
        )
        if old:
            toc = []
            for l, t, n in old:
                if n in mapping:
                    toc.append([min(l, toc[-1][0] + 1 if toc else 1), t, mapping[n]])
            d.set_toc(toc)
        return d
    except Exception:
        d.close()
        raise
    finally:
        for doc_src in opened_sources.values():
            try:
                doc_src.close()
            except Exception:
                pass


FIELDS = [
    "层级",
    "主标题",
    "副标题",
    "书内页",
    "PDF页",
    "纵坐标",
    "目录页",
    "点击区域",
    "核对提示",
]
PART = r"第[零一二三四五六七八九十百\d]+(?:篇|部分|编)"
CH = r"第[零一二三四五六七八九十百\d]+章"
CASE = r"(?:审计)?案例\s*[零一二三四五六七八九十百\d]+"
HEAD = re.compile(
    rf"^(?:{PART}|{CH}|{CASE}|本章小结|第.+?节|[一二三四五六七八九十]+、|[（(])"
)
END = re.compile(r"(?:[/／]|[.…·⋯]{2,}|\s+|[（(])\s*[（(]?([0-9]{1,4})[）)]?\s*$")


def norm(s):
    return re.sub(r"[^\w]", "", re.sub(r"(?<=\d)一(?=\d)", "—", s)).lower()


def lines(p):
    groups = []
    raw = [
        (fitz.Rect(l["bbox"]), "".join(s["text"] for s in l["spans"]).strip())
        for b in p.get_text("dict", flags=3)["blocks"]
        for l in b["lines"]
    ]
    for rect, t in sorted(raw, key=lambda z: z[0].y0 + z[0].y1):
        if not t:
            continue
        if groups:
            last = groups[-1][0][0]
            if abs(last.y0 + last.y1 - rect.y0 - rect.y1) < 0.95 * min(
                last.height, rect.height
            ):
                groups[-1].append((rect, t))
                continue
        groups.append([(rect, t)])
    out = []
    for g in groups:
        rect = fitz.Rect(g[0][0])
        for b, t in g:
            rect |= b
        out.append((rect, " ".join(t for _, t in sorted(g, key=lambda z: z[0].x0))))
    return out


def page_range(spec):
    out = []
    for x in spec.split(","):
        x = x.strip()
        if not x:
            continue
        a, _, b = x.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return sorted(set(out))


def detect(d):
    # 从卷首寻找连续密集的带页码条目。
    found = []
    for i in range(min(45, len(d))):
        a = lines(d[i])
        count = sum(bool(END.search(t)) for _, t in a)
        if count >= 4 or (
            count >= 2 and (found or "目录" in norm("".join(t for _, t in a)))
        ):
            found.append(i + 1)
        elif found:
            break
    return found


def parse(d, pages):
    entries = []
    for pn in pages:
        p = d[pn - 1]
        a = [
            (r, t)
            for r, t in lines(p)
            if not re.fullmatch(r"[-—\s]*\d+[-—\s]*", t)
            and not (
                r.y0 < 0.085 * p.rect.height and not END.search(t) and not HEAD.match(t)
            )
            and norm(t) not in ("目录", "录", "contents目录")
        ]
        k = 0
        while k < len(a):
            r, t = a[k]
            r = fitz.Rect(r)
            k += 1
            root = re.match(rf"^(?:{PART}|{CH})", t)
            if (
                root
                and norm(t) == norm(root[0])
                and k < len(a)
                and not HEAD.match(a[k][1])
            ):
                r |= a[k][0]
                t += " " + a[k][1]
                k += 1
            if not root and not END.search(t):
                for _ in range(3):
                    if k == len(a) or HEAD.match(a[k][1]) or END.search(t):
                        break
                    if not HEAD.match(t) and (
                        len(t) < 12 or a[k][0].y0 - r.y1 > r.height
                    ):
                        break
                    r |= a[k][0]
                    t += a[k][1]
                    k += 1
            m = END.search(t)
            if not m and not root:
                continue
            page = m[1] if m else ""
            main = (t[: m.start()] if m else t).strip(" .…·⋯_/／")
            if not main:
                continue
            sub = ""
            if not root and k < len(a):
                tail = []
                for b, s in a[k : k + 4]:
                    if HEAD.match(s) or END.search(s):
                        break
                    tail.append((b, s))
                    if s.endswith("项目"):
                        break
                if tail and (
                    re.match("^[—–―-]", tail[0][1]) or tail[-1][1].endswith("项目")
                ):
                    sub = re.sub(
                        r"^(?:[—–―-]+|一(?=[^、]))\s*", "", "".join(s for _, s in tail)
                    )
                    for b, _ in tail:
                        r |= b
                    k += len(tail)
            marker = re.match(CASE, main)
            if marker and not sub:
                sub = main[marker.end() :].strip(" ：:—-）)")
                main = marker[0].replace(" ", "")
            elif "——" in main and not sub:
                main, sub = main.split("——", 1)
            entries.append([main, sub, page, pn, " ".join(f"{v:.2f}" for v in r)])
    return entries


def subtitle_from_page(p, main):
    a = lines(p)
    key = norm(main)
    for k, (r, t) in enumerate(a):
        if norm(t) != key:
            continue
        parts = []
        for b, s in a[k + 1 : k + 5]:
            if b.y0 - r.y1 > 2 * r.height or HEAD.match(s) or len(s) > 55 or "。" in s:
                break
            if parts and (b.y0 - r.y1 > 0.8 * r.height or b.height < 0.78 * r.height):
                break
            if s in ("基本情况", "案例分析", "案情简介", "案例简介"):
                break
            parts.append(s)
            r = b
            if s.endswith("项目"):
                break
        value = "".join(parts)
        if value and (
            re.fullmatch(CASE, main)
            or value.startswith(("—", "-"))
            or value.endswith("项目")
        ):
            return value.lstrip("—-– ")
    return ""


def draft(d, spec, log_cb=None):
    def log(msg):
        if log_cb:
            log_cb(msg)
        else:
            _safe_print(msg)

    pages = page_range(spec) if spec else detect(d)
    old = d.get_toc()
    if pages and (pages[0] < 1 or pages[-1] > len(d)):
        raise ValueError("目录页超出范围")
    parsed = parse(d, pages)
    if not parsed:
        log("没有匹配到目录，请指定目录页范围（--toc）或手动编辑 CSV。")
        return [[l, t, "", "", n, 0, "", "", "原书签"] for l, t, n in old if n > 0]
    log(f"自动识别到目录 PDF 页: {pages}")
    body = {i + 1: norm(d[i].get_text()) for i in range(max(pages), len(d))}
    oldmap = {}
    for l, t, n in old:
        if n <= max(pages):
            continue
        t = re.sub(r"^\d+\s+", "", t).split("——")[0]
        oldmap.setdefault(norm(t), []).append(n)
    result = [
        [l, t, "", "", n, 0, "", "", "原书签"] for l, t, n in old if 0 < n <= max(pages)
    ]
    if not any("目录" in row[1] for row in result):
        result.append([1, "目录", "", "", pages[0], 0, "", "", ""])
    anchors = []
    part = chapter = section = 0
    for main, sub, printed, pn, area in parsed:
        if re.match(PART, main):
            part = 1
            chapter = section = 0
            level = 1
        elif re.match(CH, main):
            chapter = part + 1
            section = 0
            level = chapter
        elif re.match(r"^第.+?节|^[一二三四五六七八九十]+、", main):
            section = (chapter or part) + 1
            level = section
        elif main.startswith(("（", "(")):
            level = (section or chapter or part) + 1
        else:
            level = (chapter or part) + 1
        key = norm(main)
        second = norm(sub)
        hits = oldmap.get(key, [])
        status = "原书签"
        if len(hits) != 1:
            hits = [
                n
                for n, s in body.items()
                if key and key in s and (not second or second in s)
            ]
            status = "标题匹配"
            if len(hits) != 1 and second:
                hits = [
                    n
                    for n, s in body.items()
                    if key in s
                    and (
                        not re.match(CASE, main)
                        or re.search(re.escape(key) + r"(?!\d)", s)
                    )
                ]
                status = "复核副标题"
        n = hits[0] if len(hits) == 1 else ""
        if n and printed:
            anchors.append((len(result), n - int(printed)))
        result.append(
            [level, main, sub, printed, n, 0, pn, area, status if n else "待填PDF页"]
        )
    for k, row in enumerate(result):
        level, main, sub, printed, n, *_ = row
        if not n and printed and anchors:
            nearest = min(anchors, key=lambda a: abs(a[0] - k))
            guess = int(printed) + nearest[1]
            if guess in body:
                row[4] = n = guess
                row[8] = "复核邻近页差"
        if not n and re.match(rf"{PART}|{CH}", main):
            nxt = next((x[4] for x in result[k + 1 :] if x[4]), None)
            if nxt:
                tokens = re.split(rf"^(?:{PART}|{CH})", main)
                label = norm(tokens[-1])
                candidates = [
                    j
                    for j in range(nxt - 4, nxt + 1)
                    if j in body and label and label in body[j]
                ]
                if candidates:
                    row[4] = n = min(candidates, key=lambda j: len(body[j]))
                    row[8] = "复核分篇页"
        if n and row[6]:
            if sub and norm(sub) not in body.get(n, ""):
                row[8] = "复核副标题"
            if not sub and not re.match(rf"{PART}|{CH}", main):
                candidate = subtitle_from_page(d[n - 1], main)
                if candidate:
                    row[2] = candidate
                    row[8] = "复核正文副标题"
                elif re.fullmatch(CASE, main):
                    row[8] = "待补副标题"
            matches = d[n - 1].search_for(main)
            if matches:
                row[5] = round(max(0, matches[0].y0 - 18), 1)
    return result


def apply(d, records):
    toc = []
    links = []
    for level, main, sub, printed, num, y, src, area, note in records:
        if not num or not main:
            continue
        n = int(num)
        pos = float(y or 0)
        if not 1 <= n <= len(d):
            raise ValueError(f"目标页越界: {main} -> 第 {n} 页（总页数 {len(d)}）")
        title = main.strip()
        sub = sub.replace("(", "（").replace(")", "）")
        if sub:
            title += ("　" if re.fullmatch(CASE, title) else "——") + sub.strip()
        if printed:
            title = str(printed) + "　" + title
        lev = min(int(level or 1), toc[-1][0] + 1 if toc else 1)
        toc.append([lev, title, n, pos])
        if src and area:
            links.append((int(src), fitz.Rect(*map(float, area.split())), n, pos))
    if toc:
        d.set_toc(toc, collapse=1)
        d.set_pagemode("UseOutlines")
    for src in sorted({z[0] for z in links}):
        p = d[src - 1]
        group = [z for z in links if z[0] == src]
        for link in p.get_links():
            if link["kind"] == fitz.LINK_GOTO and any(
                (link["from"] & r).get_area()
                > 0.4 * min(link["from"].get_area(), r.get_area())
                for _, r, _, _ in group
            ):
                p.delete_link(link)
        for _, r, n, y in group:
            p.insert_link(
                {
                    "kind": fitz.LINK_GOTO,
                    "from": r,
                    "page": n - 1,
                    "to": fitz.Point(0, y),
                }
            )
    return links


def verify_output(out_path, d_expected, expected_toc, links):
    """保存后执行完整性核验，替代不可靠的裸 assert。"""
    with fitz.open(out_path) as v:
        if len(v) != len(d_expected):
            raise RuntimeError(f"输出页数校验失败: 期望 {len(d_expected)}，实际 {len(v)}")
        if v.get_toc() != expected_toc:
            raise RuntimeError("输出书签结构校验不一致")
        empty = []
        for i, p in enumerate(v):
            t = p.get_text()
            if t != d_expected[i].get_text():
                raise RuntimeError(f"第 {i + 1} 页文字层校验不一致")
            if not t.strip():
                empty.append(i + 1)
        bypage = {n: v[n - 1].get_links() for n in {z[0] for z in links}}
        for src, r, n, y in links:
            if not any(
                l.get("page") == n - 1 and l["from"].intersects(r) for l in bypage[src]
            ):
                raise RuntimeError(f"目录页 {src} 跳转链接校验失败")
        return {
            "pages": len(v),
            "bookmarks": len(expected_toc),
            "links": len(links),
            "size_mb": out_path.stat().st_size / 1e6,
            "empty_text_pages": empty,
        }


def run_task(args, progress_cb=None, cancel_event=None, log_cb=None):
    """统一执行入口，供 CLI 与 Windows GUI 共同调用。"""
    def log(msg):
        if log_cb:
            log_cb(msg)
        else:
            _safe_print(msg)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not getattr(args, "overwrite", False):
        raise FileExistsError("输出文件已存在，请换一个文件名或勾选覆盖")

    d = (
        build(args, progress_cb=progress_cb, cancel_event=cancel_event, log_cb=log_cb)
        if args.command == "build"
        else fitz.open(args.source)
    )
    links = []
    try:
        if not args.no_toc:
            if args.csv:
                with Path(args.csv).open(encoding="utf-8-sig", newline="") as f:
                    records = [
                        [row.get(k, "") for k in FIELDS] for row in csv.DictReader(f)
                    ]
            else:
                records = draft(d, args.toc, log_cb=log_cb)
                csv_out = out.with_suffix(".bookmarks.csv")
                table(csv_out, FIELDS, records)
                log(f"已生成书签核对表: {csv_out.name}")
            links = apply(d, records)
            need_check = sum("复核" in r[-1] or "待" in r[-1] for r in records)
            skipped = sum(not r[4] for r in records)
            log(f"书签写入完成：待复核 {need_check} 项，未写入 {skipped} 项")

        expected = d.get_toc()
        d.save(out, garbage=4, deflate=True, use_objstms=1)
        summary = verify_output(out, d, expected, links)
        log(
            f"完成！共 {summary['pages']} 页，{summary['bookmarks']} 个书签，"
            f"{summary['links']} 个目录链接，文件大小 {summary['size_mb']:.2f} MB"
        )
        if summary["empty_text_pages"] and not getattr(args, "no_ocr", False):
            log(f"无可提取文字的 PDF 页: {summary['empty_text_pages']}")
        return summary
    finally:
        d.close()


def main():
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build", help="图片、ZIP、PDF 高清压缩、OCR 与书签")
    b.add_argument("inputs", nargs="+")
    b.add_argument(
        "--mode",
        choices=["hq", "compact", "gray", "color", "bw", "auto"],
        default="hq",
        help="画质模式：hq(默认16级柔灰高清小体积)/compact(4级柔灰超轻量)/gray(净白灰阶JPEG)/color(高清彩图)/bw(优化黑白G4)",
    )
    b.add_argument("--dpi", type=int, default=300, help="目标上限 DPI（默认 300）")
    b.add_argument("--quality", type=int, default=80, help="JPEG 压缩质量 50-95（默认 80）")
    b.add_argument("--no-whiten", action="store_true", help="关闭纸底净白处理")
    b.add_argument("--no-ocr", action="store_true", help="跳过 OCR（仅快速压缩合成）")
    b.add_argument("--width", type=float, default=150, help="图片页宽，毫米")
    b.add_argument("--workers", type=int, default=2, help="并行进程数")
    b.add_argument("--cache", help="缓存目录")
    b.add_argument("--redo", action="store_true", help="把所有 PDF 页栅格化并重做 OCR")
    b.add_argument("--drop-blank", action="store_true", help="自动过滤并导出空白页")

    m = commands.add_parser("marks", help="仅修改可检索 PDF 的书签和目录链接")
    m.add_argument("source", type=Path)

    for parser in (b, m):
        parser.add_argument("-o", "--output", required=True, type=Path)
        parser.add_argument("--overwrite", action="store_true", help="允许覆盖同名输出文件")
        opts = parser.add_mutually_exclusive_group()
        opts.add_argument("--toc", help="目录所在的 PDF 页，如 7-10 或 5,7-9")
        opts.add_argument("--csv", type=Path, help="直接应用编辑后的 CSV")
        opts.add_argument("--no-toc", action="store_true")

    args = cli.parse_args()
    try:
        run_task(args)
    except FileExistsError as e:
        cli.error(str(e))


if __name__ == "__main__":
    freeze_support()
    main()

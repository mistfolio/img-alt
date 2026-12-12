"""img-alt: batch image accessibility (alt text) tool."""
from __future__ import annotations

import asyncio, base64, hashlib, html, json, os, random, re
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import httpx

PACKAGE_VERSION = "0.8.0"
# XMP idempotency namespace, deliberately not tied to PACKAGE_VERSION: bumping it invalidates
# every key already stored in the archive's images and forces paid re-processing.
TOOL_VERSION = "0.7.0"
VALID_TYPES = {"photography", "engineering", "process", "data", "math"}

def is_local_base_url(base_url: str) -> bool:
    host = urllib.parse.urlparse(base_url).hostname or ""
    return host in {"localhost", "127.0.0.1", "::1"}

def make_http_client(base_url: str, timeout: float = 120) -> httpx.AsyncClient:
    """A client that ignores system proxy settings for local Ollama/LM Studio endpoints."""
    return httpx.AsyncClient(timeout=timeout, trust_env=not is_local_base_url(base_url))
TYPE_PROMPTS = {
    "photography": "Describe the scene and content of the photo (subject, setting, notable details).",
    "engineering": "Describe dimensions, annotations, labels and numbers visible in the drawing.",
    "process": "Describe the flow, and additionally output equivalent mermaid flowchart code fenced as ```mermaid ... ``` on its own after the description.",
    "data": "Focus on the data values and the conclusions the chart/table conveys.",
    "math": "Describe axes, curves and their relations, symbols, and geometric structure.",
}

TYPE_PROMPT_LIST = "\n".join(f"   - {name}: {focus}" for name, focus in TYPE_PROMPTS.items())

SYSTEM_PROMPT = """You are an image accessibility (alt-text) writer.
1. Classify the image into exactly one of: photography (documentary photo), engineering (technical drawing), process (flowchart/diagram of a process), data (charts/tables of data), math (mathematical figure), decorative (pure decoration - skip; ONLY use this for meaningless ornaments like bullets, dividers, generic icons - a portrait or any informative image is never decorative).
2. Write a short title (max ~10 words, no trailing period) and a self-contained alt-text description of at least 64 characters, describing what the image shows for someone who cannot see it.
3. Follow the type-specific focus for the class you choose:
""" + TYPE_PROMPT_LIST + """
4. Output language: if the target language is "auto", the language of the surrounding document context (when provided) ALWAYS wins - even if the image contains text in other languages. Without context, use the language of text visible in the image, else English. When a specific language is requested, use it exactly. Report the actual output language as a BCP-47 code (prefer regional variants like zh-CN or en-US when confident).
Answer ONLY with a JSON object:
{"type": "<one of photography|engineering|process|data|math|decorative>", "title": "<short title>", "description": "<alt text>", "lang": "<BCP-47 language you used>", "mermaid": "<mermaid code or null>"}"""

@dataclass
class Stats:
    """Running counters for one batch run: processed / skipped / failed, category counts,
    token usage and cost, plus collected error strings."""
    processed: int = 0
    skipped: int = 0
    failed: int = 0
    categories: dict = field(default_factory=dict)
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    errors: list = field(default_factory=list)
    calls: int = 0       # VLM round-trips actually made (quality retries included)
    images: int = 0      # image references/files handled (skips included)
    budget_hit: bool = False

def detect_context_lang(text: str) -> str:
    """Very light BCP-47 detection from character ranges; fallback en-US."""
    counts = {
        "zh": sum(1 for c in text if "\u4e00" <= c <= "\u9fff"),
        "ja": sum(1 for c in text if "\u3040" <= c <= "\u30ff"),
        "ko": sum(1 for c in text if "\uac00" <= c <= "\ud7af"),
        "ru": sum(1 for c in text if "\u0400" <= c <= "\u04FF"),
    }
    best = max(counts, key=counts.get)
    if counts[best] > len(text) * 0.05:
        return {"zh": "zh-CN", "ja": "ja-JP", "ko": "ko-KR", "ru": "ru-RU"}[best]
    low = text.lower()
    if low.count(" und ") > 2 or low.count(" der ") > 2: return "de-DE"
    if low.count(" les ") > 2 or low.count(" et ") > 2: return "fr-FR"
    if low.count(" que ") > 2 or low.count(" los ") > 2: return "es-ES"
    return "en-US"

def file_hash(p: Path) -> str:
    """SHA-256 of the image bytes with XMP stripped out, so hashes are stable across XMP writes."""
    return content_hash_bytes(p.read_bytes(), p.suffix)

def sha256_file(p: Path) -> str:
    """SHA-256 of the raw file bytes (XMP included), for before/after provenance records."""
    return hashlib.sha256(p.read_bytes()).hexdigest()

def content_hash_bytes(data: bytes, suffix: str) -> str:
    """Content hash straight from bytes already read, using the same XMP-stripping rules."""
    return hashlib.sha256(_image_bytes_from_data(data, suffix)).hexdigest()

def _image_bytes(p: Path) -> bytes:
    return _image_bytes_from_data(p.read_bytes(), p.suffix)

def _image_bytes_from_data(data: bytes, suffix: str) -> bytes:
    """Image bytes excluding XMP, so hashes are stable across XMP writes.

    JPEG: XMP is an APP1 segment mid-file -> drop the whole segment.
    Others: trailing xpacket -> splice out.
    """
    if suffix.lower() in {".jpg", ".jpeg"} and data[:2] == b"\xff\xd8":
        i = 2
        out = bytearray(data[:2])
        while i < len(data) - 1:
            if data[i] != 0xFF:
                return bytes(out) + data[i:]
            marker = data[i + 1]
            if marker == 0xDA:
                return bytes(out) + data[i:]
            L = int.from_bytes(data[i + 2:i + 4], "big")
            seg_end = i + 2 + L
            if marker == 0xE1 and data[i + 4:i + 33] == b"http://ns.adobe.com/xap/1.0/\x00":
                i = seg_end  # drop XMP APP1
                continue
            out += data[i:seg_end]
            i = seg_end
        return bytes(out) + data[i:]
    if suffix.lower() == ".svg":
        # strip our <metadata> XMP wrapper and injected <title>/<desc> so the hash is
        # stable across XMP/desc writes (P1-8 SVG idempotency)
        text = data.decode("utf-8", errors="ignore")
        text = re.sub(r"<metadata[^>]*>.*?</metadata>", "", text, flags=re.S)
        text = re.sub(r"<desc>.*?</desc>", "", text, flags=re.S, count=1)
        text = re.sub(r"<title>.*?</title>", "", text, flags=re.S, count=1)
        return text.encode()
    if suffix.lower() == ".png":
        # strip XMP iTXt chunks so hashes are stable across XMP writes
        try:
            out = bytearray(data[:8])
            for typ, s, e, _ in _png_chunks(data):
                if not (typ == b"iTXt" and data[s+8:e-4].startswith(b"XML:com.adobe.xmp")):
                    out += data[s:e]
            return bytes(out)
        except Exception:
            return data
    if b"<?xpacket" in data:
        s = data.index(b"<?xpacket")
        e = data.find(b"<?xpacket end", s)
        if e != -1:
            end = data.find(b"?>", e)
            if end != -1:
                return data[:s] + data[end + 2:]
    return data

def idempotency_key_for_hash(image_hash: str, version: str = TOOL_VERSION) -> str:
    """XMP idempotency key from a precomputed content hash (avoids re-reading the file)."""
    return hashlib.sha256(f"{image_hash}:{version}".encode()).hexdigest()

def idempotency_key(p: Path, version: str = TOOL_VERSION) -> str:
    """XMP idempotency key = SHA-256(image hash + tool version); changing TOOL_VERSION invalidates existing keys."""
    return idempotency_key_for_hash(file_hash(p), version)

# ---------------- XMP ----------------

def _xmp_packet(description: str, idem_key: str, lang: str, model: str, image_hash: str, title: str = "") -> str:
    """Build a full XMP packet (dc:title, dc:description, ialt:* metadata) as a UTF-8 string."""
    esc = (description.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    tesc = (title or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    title_xml = f"""
   <dc:title>
    <rdf:Alt>
     <rdf:li xml:lang="{lang}">{tesc}</rdf:li>
    </rdf:Alt>
   </dc:title>""" if tesc else ""
    return f"""<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="img-alt/{TOOL_VERSION}">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:ialt="https://img-alt.local/ns/1.0/">{title_xml}
   <dc:description>
    <rdf:Alt>
     <rdf:li xml:lang="{lang}">{esc}</rdf:li>
    </rdf:Alt>
   </dc:description>
   <ialt:idempotencyKey>{idem_key}</ialt:idempotencyKey>
   <ialt:imageHash>{image_hash}</ialt:imageHash>
   <ialt:lang>{lang}</ialt:lang>
   <ialt:model>{model}</ialt:model>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"""

_XMP_KEY_RE = re.compile(r"<ialt:idempotencyKey>([^<]+)</ialt:idempotencyKey>")
_HASH_RE = re.compile(r"<ialt:imageHash>([^<]+)</ialt:imageHash>")
_TITLE_RE = re.compile(r"<dc:title>.*?<rdf:li xml:lang=\"[^\"]+\">([^<]+)</rdf:li>", re.S)
# Anchor on the dc:description block so we can never pick up the title's rdf:li (P0-1);
# html.unescape restores entities (&amp; etc.) written into the packet.
_DESC_BLOCK_RE = re.compile(r"<dc:description>(.*?)</dc:description>", re.S)
_DESC_LI_RE = re.compile(r'<rdf:li xml:lang="([^"]+)">([^<]+)</rdf:li>')

def read_xmp_alt(data: bytes) -> tuple[str | None, str | None]:
    """Return (idempotency_key, description) from raw image bytes if an XMP packet exists."""
    try:
        text = data.decode("utf-8", errors="ignore")
    except Exception:
        return None, None
    m = _XMP_KEY_RE.search(text)
    hm = _HASH_RE.search(text)
    desc = None
    d = _DESC_BLOCK_RE.search(text)
    if d:
        li = _DESC_LI_RE.search(d.group(1))
        if li:
            desc = html.unescape(li.group(2))
    t = _TITLE_RE.search(text)
    title = html.unescape(t.group(1)) if t else None
    return (m.group(1) if m else None, desc,
            hm.group(1) if hm else None, title)

def _jpeg_write_xmp(data: bytes, packet: bytes) -> bytes:
    """JPEG: XMP lives in an APP1 segment ("http://ns.adobe.com/xap/1.0/\x00"); segment
    length must match the payload, so replace/insert at segment level, not byte level."""
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a jpeg")
    i = 2
    xmp_range = None
    sos = len(data)
    while i < len(data) - 1:
        if data[i] != 0xFF:
            break
        marker = data[i + 1]
        if marker == 0xDA:
            sos = i
            break
        L = int.from_bytes(data[i + 2:i + 4], "big")
        if marker == 0xE1 and data[i + 4:i + 33] == b"http://ns.adobe.com/xap/1.0/\x00":
            xmp_range = (i, i + 2 + L)
        i += 2 + L
    payload = b"http://ns.adobe.com/xap/1.0/\x00" + packet
    if len(payload) > 0xFFFF - 2:
        raise ValueError("xmp packet too large for one APP1 segment")
    newseg = b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload  # JPEG seg length includes itself
    if xmp_range:
        s, e = xmp_range
        return data[:s] + newseg + data[e:]
    return data[:sos] + newseg + data[sos:]

def atomic_write_bytes(p: Path, data: bytes):
    """Temp file + os.replace so an interrupted run never leaves a truncated image."""
    tmp = p.with_suffix(p.suffix + ".tmp-imgalt")
    tmp.write_bytes(data)
    os.replace(tmp, p)

def atomic_write_text(p: Path, text: str):
    tmp = p.with_suffix(p.suffix + ".tmp-imgalt")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)

# ---------------- PNG chunk-level XMP (P0-3) ----------------

def _png_chunks(data: bytes):
    """Yield (type, start, end, crc_ok) for every chunk of a PNG byte string."""
    import struct, zlib
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a png")
    i = 8
    while i + 8 <= len(data):
        ln = struct.unpack(">I", data[i:i+4])[0]
        typ = data[i+4:i+8]
        chunk_end = i + 12 + ln
        crc_ok = i + 8 + ln + 4 <= len(data) and \
                 struct.unpack(">I", data[i+8+ln:i+12+ln])[0] == zlib.crc32(data[i+4:i+8+ln]) & 0xFFFFFFFF
        yield typ, i, chunk_end, crc_ok
        i = chunk_end

def _png_make_chunk(typ: bytes, payload: bytes) -> bytes:
    import struct, zlib
    return (struct.pack(">I", len(payload)) + typ + payload
            + struct.pack(">I", zlib.crc32(typ + payload) & 0xFFFFFFFF))

def _png_write_xmp(data: bytes, packet: bytes) -> bytes:
    """PNG: XMP lives in an uncompressed iTXt chunk (keyword XML:com.adobe.xmp).
    Chunk-level rewrite with recomputed length+CRC; old XMP iTXt chunks are removed."""
    chunks = []  # (typ, payload)
    for typ, s, e, _ in _png_chunks(data):
        chunks.append((typ, data[s+8:e-4]))
    payload = b"XML:com.adobe.xmp\x00\x00\x00\x00\x00" + packet
    new_chunk = _png_make_chunk(b"iTXt", payload)
    out = bytearray(data[:8])
    inserted = False
    for typ, pl in chunks:
        if typ == b"iTXt" and pl.startswith(b"XML:com.adobe.xmp"):
            if not inserted:
                out += new_chunk
                inserted = True
            continue  # drop old XMP chunks
        out += _png_make_chunk(typ, pl)
        if typ == b"IHDR" and not inserted:
            out += new_chunk
            inserted = True
    return bytes(out)

def _png_has_xmp(data: bytes) -> bool:
    try:
        return any(typ == b"iTXt" and data[s+8:e-4].startswith(b"XML:com.adobe.xmp")
                   for typ, s, e, _ in _png_chunks(data))
    except Exception:
        return False

# ---------------- SVG XMP inside <metadata> (P0-2) ----------------

_SVG_META_RE = re.compile(r"<metadata[^>]*>.*?</metadata>", re.S)

def _svg_strip_packet(text: str) -> str:
    """Remove only our XMP packet: the broken trailing form (after </svg>) and our
    own <metadata> wrapper (identified by the ialt namespace). Original SVG metadata
    (cc:Work etc.) must be preserved."""
    # first drop our whole <metadata> wrapper (identified by the ialt namespace)
    for m in _SVG_META_RE.finditer(text):
        if "ialt:" in m.group(0) or "img-alt" in m.group(0):
            text = text[:m.start()] + text[m.end():]
            break
    # then drop any leftover trailing packet (v0.6.x corruption form)
    if "<?xpacket" in text:
        s = text.index("<?xpacket")
        e = text.find("<?xpacket end", s)
        if e != -1:
            end = text.find("?>", e)
            if end != -1:
                text = text[:s] + text[end + 2:]
    return text

def _svg_write_xmp(text: str, packet: str) -> str:
    """Embed the packet inside a <metadata> element before </svg> (valid XML inside the root)."""
    text = _svg_strip_packet(text)
    meta = "<metadata>\n" + packet + "\n</metadata>"
    m = re.search(r"</svg\s*>", text)
    if m:
        return text[:m.start()] + meta + text[m.start():]
    return text + meta

def repair_broken_svg(p: Path) -> bool:
    """Fix v0.6.x corruption: XMP packet appended after the last </svg> -> remove it
    (title/desc already injected inside the root stay untouched). Returns True when modified."""
    raw = p.read_text(errors="ignore")
    i = raw.rfind("</svg>")
    if i == -1 or "<?xpacket" not in raw[i + len("</svg>"):]:
        return False
    tail = raw[i + len("</svg>"):]
    s = tail.find("<?xpacket")
    e = tail.find("<?xpacket end", s)
    if e != -1:
        end = tail.find("?>", e)
        if end != -1:
            tail = tail[:s] + tail[end + 2:]
    fixed = raw[:i + len("</svg>")] + tail
    atomic_write_text(p, fixed)
    return True

SIDECAR_SUFFIX = ".img-alt.json"

def sidecar_path(p: Path) -> Path:
    """Sidecar JSON path for --xmp=never: <stem>.img-alt.json beside the image."""
    return p.with_name(p.stem + SIDECAR_SUFFIX)

def write_sidecar_json(p: Path, rec: dict):
    """Write the alt record beside the image (used when the image bytes must stay untouched)."""
    atomic_write_text(sidecar_path(p), json.dumps(rec, ensure_ascii=False, indent=1) + "\n")

def write_xmp(p: Path, description: str, lang: str, model: str, idem_key: str, title: str = "",
              image_hash: str | None = None):
    """Embed the XMP packet in place: APP1 segment (JPEG), iTXt chunk (PNG),
    <metadata> element inside the root (SVG); atomic on every path."""
    data = p.read_bytes()
    packet = _xmp_packet(description, idem_key, lang, model, image_hash or file_hash(p), title)
    ext = p.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        atomic_write_bytes(p, _jpeg_write_xmp(data, packet.encode()))
    elif ext == ".png":
        atomic_write_bytes(p, _png_write_xmp(data, packet.encode()))
    elif ext == ".svg":
        atomic_write_text(p, _svg_write_xmp(p.read_text(errors="ignore"), packet))
    else:
        if b"<?xpacket" in data:
            s = data.index(b"<?xpacket")
            e = data.index(b"<?xpacket end", s)
            end = data.index(b"?>", e) + 2
            atomic_write_bytes(p, data[:s] + packet.encode() + data[end:])
        else:
            atomic_write_bytes(p, data + packet.encode())

# ---------------- image type branching ----------------

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".svg", ".gif", ".webp", ".mmd"}

def classify_file(p: Path) -> str:
    """Map a file to its pipeline kind ('jpeg'/'png'/'svg'/'gif'/'webp'/'mmd'), or '' when unsupported."""
    ext = p.suffix.lower()
    if ext in {".jpg", ".jpeg"}: return "jpeg"
    return ext.lstrip(".") if ext in {".png", ".svg", ".gif", ".webp", ".mmd"} else ""

def looks_like_formula_svg(p: Path) -> bool:
    """Small SVG whose content is likely rendered LaTeX -> extract text instead of VLM."""
    try:
        text = p.read_text(errors="ignore")[:20000]
    except Exception:
        return False
    # Only confident formula renders (MathML/MathJax output) skip the VLM;
    # hand-drawn SVG geometry still goes to the VLM.
    return "<math" in text or "MathJax" in text or "mathvariant" in text

def svg_extract_text(p: Path) -> str:
    """Concatenated text of <text>/<tspan>/<title>/<desc> elements of an SVG, for formula extraction."""
    text = p.read_text(errors="ignore")
    try:
        root = ET.fromstring(re.sub(r"&(?!(amp|lt|gt|quot|apos|#))", "&amp;", text))
        parts = [t.text or "" for t in root.iter() if t.tag.split("}")[-1] in {"text", "tspan", "title", "desc"}]
        return " ".join(x for x in parts if x).strip()
    except ET.ParseError:
        return ""

def is_decorative_image(p: Path) -> bool:
    """True when the image is a tiny ornament (raster longest side < 16px) or a
    near-solid-color small image (single dominant color, <= 64px) - both safe to
    mark decorative locally without a VLM call."""
    if p.suffix.lower() == ".svg":
        return False  # formula svgs keep the LaTeX path; real svgs go to the VLM
    try:
        from PIL import Image
        with Image.open(p) as im:
            im = _load_exif_upright(im)
            w, h = im.size
            if max(w, h) < 16:
                return True
            if max(w, h) <= 64:
                small = im.convert("RGB").resize((8, 8))
                colors = small.getcolors(64)
                if colors and len(colors) <= 2:
                    return True
        return False
    except Exception:
        return False

# ---------------- VLM call ----------------

def _svg_to_png(p: Path) -> bytes | None:
    """macOS QuickLook thumbnail; returns PNG bytes or None."""
    import subprocess, tempfile
    with tempfile.TemporaryDirectory() as td:
        try:
            subprocess.run(["qlmanage", "-t", "-s", "1024", "-o", td, str(p)],
                           capture_output=True, timeout=30)
            out = Path(td) / (p.stem + ".svg.png")
            if out.exists():
                return out.read_bytes()
        except Exception:
            pass
    return None

def _gif_frame_png(p: Path, note: list) -> bytes | None:
    """Representative frame of a GIF as PNG bytes; appends a frame-count note."""
    try:
        from PIL import Image
        with Image.open(p) as im:
            n = getattr(im, "n_frames", 1)
            note.append(f" (animated GIF, {n} frames)")
            im.seek(min(1, n - 1))
            import io
            buf = io.BytesIO()
            im.convert("RGB").save(buf, "PNG")
            return buf.getvalue()
    except Exception:
        return None

VLM_MAX_SIDE = 1024          # pre-downsample target longest side (px)
VLM_TRIGGER_BYTES = 1 << 20  # source file larger than 1MB -> downsample
VLM_TRIGGER_SIDE = 2048      # decoded image longest side larger than this -> downsample
VLM_HARD_CAP = 4096          # hard limit: sent image must never exceed this on either side

def _human_size(n: int) -> str:
    """Format a byte count as KB/MB for progress and report lines."""
    return f"{n / (1 << 20):.1f}MB" if n >= 1 << 20 else f"{n / 1024:.0f}KB"

VLM_MAX_ENCODED_BYTES = 4 << 20  # encoded data-url payload must stay under 4MB (HTTP 413 guard)

def _encode_image_bytes(im, fmt: str, quality: int | None = None) -> bytes:
    """Encode a PIL image to bytes with a byte budget: shrink quality, then scale
    down 25% per step until the payload fits VLM_MAX_ENCODED_BYTES (P1-11)."""
    import io
    from PIL import Image
    scale = 1.0
    q = quality or 90
    for _ in range(12):
        img = im if scale >= 1.0 else im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
        buf = io.BytesIO()
        if fmt == "PNG":
            img.save(buf, "PNG")
        else:
            img.save(buf, "JPEG", quality=q)
        b = buf.getvalue()
        if len(b) <= VLM_MAX_ENCODED_BYTES:
            return b
        if q > 50:
            q -= 10  # first lower quality, then geometry
        else:
            scale *= 0.75
    return b

def _load_exif_upright(im):
    """Apply EXIF orientation so the VLM sees the image as the photographer did (P1-10)."""
    try:
        from PIL import ImageOps
        return ImageOps.exif_transpose(im)
    except Exception:
        return im

def _hard_cap_bytes(data: bytes, mime: str) -> tuple[str, str, dict] | None:
    """Hard size cap for the VLM: either side must be <= VLM_HARD_CAP (4096px).

    Keeps the aspect ratio and, when possible, the original format
    (PNG stays PNG; everything else is re-encoded as JPEG q90).
    Returns None when the image already fits.
    """
    from PIL import Image
    import io
    try:
        with Image.open(io.BytesIO(data)) as im:
            im = _load_exif_upright(im)
            w, h = im.size
            if max(w, h) <= VLM_HARD_CAP and len(data) <= VLM_MAX_ENCODED_BYTES:
                return None
            scale = min(VLM_HARD_CAP / max(w, h), 1.0) if max(w, h) > VLM_HARD_CAP else 1.0
            resized = im if scale >= 1.0 else im.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
            fmt = "PNG" if mime == "image/png" else "JPEG"
            out = _encode_image_bytes(resized, fmt, 90)
            nw, nh = resized.size
    except Exception:
        return None
    out_mime = "image/png" if fmt == "PNG" else "image/jpeg"
    from_ = f"{w}x{h}"
    to = f"{nw}x{nh}"
    url = f"data:{out_mime};base64,{base64.b64encode(out).decode()}"
    return url, f" (scaled {from_} -> {to} to fit VLM caps)", {"from": from_, "to": to}


def _downsample_bytes(data: bytes, mime: str, src_bytes: int) -> tuple[str, str, dict] | None:
    """Pre-downsample a raster payload for the VLM when it is oversized.

    Priority: (1) hard cap -- either decoded side > 4096px -> scale to fit,
    keeping format when possible; (2) source file > 1MB or decoded longest
    side > 2048px -> scale to a 1024px longest side JPEG (quality 85).
    Returns (data-url, note, resized-info), or None when no downsampling is needed.
    """
    hard = _hard_cap_bytes(data, mime)
    if hard is not None:
        return hard
    from PIL import Image
    import io
    try:
        with Image.open(io.BytesIO(data)) as im:
            im = _load_exif_upright(im)
            w, h = im.size
            if src_bytes <= VLM_TRIGGER_BYTES and max(w, h) <= VLM_TRIGGER_SIDE and len(data) <= VLM_MAX_ENCODED_BYTES:
                return None
            im = im.convert("RGB")
            im.thumbnail((VLM_MAX_SIDE, VLM_MAX_SIDE))
            out = _encode_image_bytes(im, "JPEG", 85)
            nw, nh = im.size
    except Exception:
        return None
    from_ = f"{w}x{h} {_human_size(src_bytes)}"
    to = f"{nw}x{nh}"
    url = f"data:image/jpeg;base64,{base64.b64encode(out).decode()}"
    return url, f" (pre-downsampled from {from_})", {"from": from_, "to": to}

def encode_image(p: Path) -> tuple[str, str, dict | None]:
    """Return (data-url, note, resized-info).

    svg/gif are converted to PNG for VLM compatibility; oversized payloads
    (>1MB source or >2048px decoded longest side) are pre-downsampled to a
    1024px JPEG; anything whose either side exceeds 4096px is scaled down to
    fit that hard cap (format preserved when possible). These are temporary
    VLM-only representations (never written back to disk).
    """
    kind = classify_file(p)
    note = ""
    src_size = p.stat().st_size
    if kind == "svg":
        png = _svg_to_png(p)
        if png:
            out = _downsample_bytes(png, "image/png", src_size)
            if out is None:
                out = (f"data:image/png;base64,{base64.b64encode(png).decode()}", note, None)
            return out
        kind = "svg"  # fall through to raw
    elif kind == "gif":
        parts: list = []
        png = _gif_frame_png(p, parts)
        if png:
            note = "".join(parts)
            out = _downsample_bytes(png, "image/png", src_size)
            if out is None:
                out = (f"data:image/png;base64,{base64.b64encode(png).decode()}", note, None)
            else:
                out = (out[0], note + out[1], out[2])
            return out
    mime = {"png": "image/png", "jpeg": "image/jpeg", "jpg": "image/jpeg", "svg": "image/svg+xml",
            "gif": "image/gif", "webp": "image/webp"}[kind]
    data = p.read_bytes()
    out = _downsample_bytes(data, mime, src_size)
    if out is None:
        out = (f"data:{mime};base64,{base64.b64encode(data).decode()}", note, None)
    return out

class VLMClientError(Exception):
    """Non-retryable client-side HTTP error (401/403/400/404 etc, not 429)."""

class CircuitBreaker:
    """Trip after N consecutive client errors (401/400 class): long runs must stop
    instead of burning through the whole library with a broken key/model (P1-12)."""
    def __init__(self, threshold: int = 20):
        self.threshold = threshold
        self.consecutive = 0
        self.tripped = False
        self.last_error: str | None = None

    def record_client_error(self, err: str):
        self.consecutive += 1
        self.last_error = err
        if self.consecutive >= self.threshold:
            self.tripped = True

    def record_success(self):
        self.consecutive = 0

def _build_messages(img_path: Path, lang: str, context: str, *, retry_note: str | None = None,
                    temperature: float = 0.2) -> tuple[list, float, dict | None]:
    """Build the VLM chat messages (system prompt, optional context, image data-url); returns
    (messages, temperature, resized-info)."""
    url, note, resized = encode_image(img_path)
    if lang == "auto":
        lang = detect_context_lang(context) if context else "en-US"
    lang_instr = f"Target language: {lang} (use exactly this language)."
    user_text = f"{lang_instr}{(' Image note:' + note) if note else ''}"
    if retry_note:
        user_text += "\n" + retry_note
    content = [{"type": "text", "text": user_text},
               {"type": "image_url", "image_url": {"url": url}}]
    if context:
        content.insert(0, {"type": "text", "text": "Surrounding document context:\n" + context})
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
    return messages, temperature, resized

async def _post_chat(client: httpx.AsyncClient, base_url: str, api_key: str, model: str,
                     messages: list, temperature: float, max_retries: int = 3,
                     timeout: float = 120) -> dict:
    """POST once-or-retried; returns parsed obj + usage. Client errors (non-429) fail immediately."""
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": 1024}
    delay = 2.0
    last_err = None
    for attempt in range(max_retries + 1):
        try:
            r = await client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload,
                                  headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout)
            if r.status_code == 429:
                retry_after = r.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else delay
                last_err = RuntimeError(f"HTTP 429 rate limited (Retry-After={retry_after})")
                if attempt < max_retries:
                    await asyncio.sleep(wait); delay *= 2
                continue
            if 400 <= r.status_code < 500:
                raise VLMClientError(f"HTTP {r.status_code} client error (not retried): {r.text[:300]}")
            r.raise_for_status()
            data = r.json()
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            m = re.search(r"\{.*\}", text, re.S)
            obj = json.loads(m.group(0)) if m else json.loads(text)
            return {"obj": obj, "tokens_in": usage.get("prompt_tokens", 0), "tokens_out": usage.get("completion_tokens", 0)}
        except VLMClientError:
            raise
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                await asyncio.sleep(delay + random.random()); delay *= 2
    raise RuntimeError(f"VLM call failed after retries: {last_err}")

async def call_vlm(client: httpx.AsyncClient, base_url: str, api_key: str, model: str,
                   img_path: Path, lang: str, context: str,
                   temperature: float = 0.2, timeout: float = 120) -> dict:
    """One VLM round-trip for an image: encode, POST, parse JSON answer; attaches resize info."""
    messages, _, resized = _build_messages(img_path, lang, context, temperature=temperature)
    result = await _post_chat(client, base_url, api_key, model, messages, temperature,
                              timeout=timeout)
    if resized:
        result["resized"] = resized
    result.setdefault("lang", lang)
    return result

QUALITY_RETRY_INSTRUCTION = ("Your previous answer did not meet the requirements ({problems}). "
    "Rewrite it: expand the description to at least 64 characters (at least 40 if written in Chinese) "
    "and always include a short title. Answer again with the same JSON format.")

def quality_problems(obj: dict, lang: str) -> list[str]:
    """Returns list of unqualified aspects of a VLM answer (empty = qualified)."""
    itype = obj.get("type", "")
    desc = obj.get("description", "")
    title = (obj.get("title") or "").strip()
    problems = []
    if itype not in VALID_TYPES:
        problems.append(f"invalid type {itype!r}")
    cjk = sum(1 for c in desc if "\u4e00" <= c <= "\u9fff")
    min_len = 40 if cjk > len(desc) * 0.5 else 64
    if len(desc) < min_len:
        problems.append(f"description too short ({len(desc)} < {min_len})")
    if not title:
        problems.append("missing title")
    return problems

# ---------------- single-image processing ----------------

async def process_image(p: Path, *, out_dir: Path | None, lang: str, model: str,
                        base_url: str, api_key: str, context: str, stats: Stats,
                        no_write: bool = False, client: httpx.AsyncClient | None = None,
                        cache: dict | None = None, breaker: CircuitBreaker | None = None,
                        xmp_mode: str = "always", mermaid_dir: Path | None = None,
                        write_mermaid_files: bool = True, write_sidecar: bool = False,
                        budget_usd: float | None = None, price_in: float | None = None,
                        price_out: float | None = None,
                        max_alt_chars: int | None = None,
                        force: bool = False, timeout: float = 120,
                        temperature: float = 0.2) -> dict | None:
    """Process one image; returns a jsonl record or None when skipped/failed. Increments stats.

    no_write:  call the VLM but only return the record (preview jsonl), write nothing.
    cache:     per-run content-hash -> result dict; identical content calls the VLM once
               but every path still gets its own XMP/jsonl write (P0-6).
    breaker:   circuit breaker over consecutive client errors (P1-12).
    xmp_mode:  "always"/"auto" embeds XMP in the image; "never" leaves image bytes untouched
               and writes a <stem>.img-alt.json sidecar when write_sidecar is set.
    mermaid_dir / write_mermaid_files: where (and whether) process diagrams get a .mmd file.
    budget_usd: stop calling the VLM once the run's estimated cost reaches this value.
    max_alt_chars: optional hard cap on the description length.
    force:    ignore the existing-XMP idempotency key and the local decorative pre-check.
    timeout:  per-request HTTP timeout in seconds.
    temperature: sampling temperature for the VLM.
    """
    kind = classify_file(p)
    if not kind:
        return None
    xmp_mode = "always" if xmp_mode == "auto" else xmp_mode
    write_meta = not no_write and xmp_mode != "never"

    if breaker is not None and breaker.tripped:
        stats.skipped += 1
        return None

    raw = p.read_bytes()
    h = content_hash_bytes(raw, p.suffix)
    sha_before = hashlib.sha256(raw).hexdigest()
    idem = idempotency_key_for_hash(h)

    def finalize(rec: dict, written: bool = False) -> dict:
        """Attach provenance fields and, in --xmp=never mode, the sidecar JSON."""
        rec["sha256_before"] = sha_before
        rec["xmp_written"] = bool(written)
        rec["sha256_after"] = sha256_file(p) if written else sha_before
        if write_sidecar and not written and not no_write and kind != "mmd":
            write_sidecar_json(p, rec)
        return rec

    def maybe_mermaid(code: str):
        if write_mermaid_files:
            write_mermaid(p, code, mermaid_dir or out_dir)

    # local decorative pre-check: tiny raster ornaments skip the VLM for free (P0-6)
    if kind != "mmd" and is_decorative_image(p) and not no_write and not force:
        written = False
        if write_meta:
            write_xmp(p, "Decorative image", lang, "decorative-local", idem, image_hash=h)
            written = True
        rec = {"path": str(p), "hash": h, "type": "decorative", "title": "",
               "description": "Decorative image", "lang": lang, "model": "decorative-local",
               "tokens": {"in": 0, "out": 0}, "decorative": True}
        stats.skipped += 1; stats.categories["decorative"] = stats.categories.get("decorative", 0) + 1
        return finalize(rec, written)

    # content-hash dedupe: reuse a previous result for identical image bytes
    cached = cache.get(h) if cache is not None else None
    if cached is not None and not no_write:
        rec = dict(cached)
        rec["hash"] = h
        written = False
        if write_meta:
            write_xmp(p, rec["description"], rec.get("lang", lang), model, idem, rec.get("title", ""),
                      image_hash=h)
            if kind == "svg":
                write_svg_desc(p, rec["description"], rec.get("title", ""))
            written = True
        if rec.get("type") == "process" and rec.get("mermaid"):
            maybe_mermaid(rec["mermaid"])
        stats.processed += 1; stats.categories[rec["type"]] = stats.categories.get(rec["type"], 0) + 1
        rec["path"] = str(p)
        rec["deduped"] = True
        return finalize(rec, written)

    if kind == "mmd":
        try:
            text = p.read_text()
            rec = {"path": str(p), "hash": h, "type": "process",
                   "description": "Mermaid source validated.", "lang": lang, "model": "none",
                   "mermaid": text, "tokens": {"in": 0, "out": 0}}
            if not no_write:
                maybe_mermaid(text)
            stats.processed += 1; stats.categories["process"] = stats.categories.get("process", 0) + 1
            return finalize(rec)
        except Exception as e:
            stats.failed += 1; stats.errors.append(f"{p}: {e}")
            return None

    # idempotency: existing XMP with matching key
    existing_key, existing_desc, existing_hash, existing_title = read_xmp_alt(raw)
    if not force and existing_desc and existing_key == idem:
        stats.skipped += 1
        if write_sidecar and not no_write:
            # --xmp=never: reuse the stored packet for a sidecar/jsonl record, no VLM call
            rec = {"path": str(p), "hash": h, "title": existing_title or "",
                   "description": existing_desc, "lang": lang, "model": "xmp-reuse",
                   "tokens": {"in": 0, "out": 0}}
            return finalize(rec)
        return None

    # svg formula shortcut
    if kind == "svg" and looks_like_formula_svg(p):
        tex = svg_extract_text(p)
        if tex and len(tex) >= 8:
            desc = f"Rendered mathematical formula: {tex}" if not lang.startswith("zh") else f"渲染的数学公式：{tex}"
            title = tex[:60]
            written = False
            if write_meta:
                write_svg_desc(p, desc, title)
                write_xmp(p, desc, lang, "svg-text-extract", idem, title, image_hash=h)
                written = True
            rec = {"path": str(p), "hash": h, "type": "math", "title": title, "description": desc,
                   "lang": lang, "model": "svg-text-extract", "tokens": {"in": 0, "out": 0}}
            if cache is not None:
                cache[h] = {k: rec[k] for k in ("type", "title", "description", "lang", "model", "tokens")}
            stats.processed += 1; stats.categories["math"] = stats.categories.get("math", 0) + 1
            return finalize(rec, written)

    def over_budget() -> bool:
        if budget_usd is None:
            return False
        if compute_cost(stats.tokens_in, stats.tokens_out, price_in, price_out) < budget_usd:
            return False
        stats.skipped += 1
        stats.budget_hit = True
        return True

    if over_budget():
        return None
    if client is None:
        client = make_http_client(base_url, timeout)
    try:
        stats.calls += 1
        result = await call_vlm(client, base_url, api_key, model, p, lang, context,
                                temperature=temperature, timeout=timeout)
        obj, tin, tout = result["obj"], result["tokens_in"], result["tokens_out"]
    except VLMClientError as e:
        if breaker is not None:
            breaker.record_client_error(f"{p}: {e}")
        stats.failed += 1; stats.errors.append(f"{p}: {e}")
        return None
    except Exception as e:
        stats.failed += 1; stats.errors.append(f"{p}: {e}")
        return None
    if breaker is not None:
        breaker.record_success()

    itype = obj.get("type", "")
    desc = obj.get("description", "")
    title = (obj.get("title") or "").strip()
    out_lang = (obj.get("lang") or lang).strip()
    if itype == "decorative":
        if write_meta:
            write_xmp(p, "Decorative image", out_lang or lang, model, idem, image_hash=h)
        stats.skipped += 1; stats.categories["decorative"] = stats.categories.get("decorative", 0) + 1
        return None
    cjk = sum(1 for c in desc if "\u4e00" <= c <= "\u9fff")
    min_len = 40 if cjk > len(desc) * 0.5 else 64
    # quality check with one expansion retry (P0-4)
    problems = quality_problems(obj, lang)
    if problems and not over_budget():
        retry_note = QUALITY_RETRY_INSTRUCTION.format(problems=", ".join(problems))
        try:
            messages, temp, _ = _build_messages(p, lang, context, retry_note=retry_note, temperature=0.7)
            stats.calls += 1
            r2 = await _post_chat(client, base_url, api_key, model, messages, temp,
                                  timeout=timeout)
            obj2 = r2["obj"]
            tin += r2["tokens_in"]; tout += r2["tokens_out"]
            if not quality_problems(obj2, lang):
                obj = obj2
        except Exception:
            pass
        desc = obj.get("description", "")
        title = (obj.get("title") or "").strip()
        cjk = sum(1 for c in desc if "\u4e00" <= c <= "\u9fff")
        min_len = 40 if cjk > len(desc) * 0.5 else 64
        itype = obj.get("type", "")
    if itype not in VALID_TYPES or len(desc) < min_len or not title:
        stats.failed += 1
        stats.errors.append(f"{p}: unqualified (type={itype!r}, desc_len={len(desc)}, title={bool(title)})")
        return None
    if max_alt_chars and len(desc) > max_alt_chars:
        desc = desc[:max_alt_chars].rstrip()

    mermaid = obj.get("mermaid")
    written = False
    if not no_write:
        if write_meta:
            if kind == "svg":
                write_svg_desc(p, desc, title)
            write_xmp(p, desc, out_lang, model, idem, title, image_hash=h)
            written = True
        if itype == "process" and mermaid:
            maybe_mermaid(mermaid)

    stats.processed += 1
    stats.categories[itype] = stats.categories.get(itype, 0) + 1
    stats.tokens_in += tin; stats.tokens_out += tout
    rec = {"path": str(p), "hash": h, "type": itype, "title": title, "description": desc,
           **({"mermaid": mermaid} if mermaid else {}),
           "lang": out_lang, "model": model, "tokens": {"in": tin, "out": tout},
           **({"resized": result.get("resized")} if result.get("resized") else {})}
    if cache is not None:
        cache[h] = {k: rec[k] for k in ("type", "title", "description", "lang", "model", "tokens")}
        if mermaid:
            cache[h]["mermaid"] = mermaid
    return finalize(rec, written)


def write_mermaid(img_path: Path, code: str, out_dir: Path | None):
    """Write a companion <stem>.mmd file with the mermaid code (fences stripped)."""
    code = code.strip()
    if code.startswith("```"):
        code = re.sub(r"^```\w*\n?|```$", "", code).strip()
    dest = (out_dir or img_path.parent) / (img_path.stem + ".mmd")
    if dest.resolve() == img_path.resolve():
        return  # .mmd input: the source already is its own companion, never rewrite it
    dest.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(dest, code)

def write_svg_desc(p: Path, description: str, title: str = ""):
    """Inject/refresh <title> and <desc> elements inside an SVG file (atomic write)."""
    text = p.read_text(errors="ignore")
    esc = (description.replace("\r", " ").replace("\n", " ")
           .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    tesc = ((title or "").replace("\r", " ").replace("\n", " ")
            .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    text = re.sub(r"<desc>.*?</desc>\s*", "", text, flags=re.S, count=1)
    text = re.sub(r"<title>.*?</title>\s*", "", text, flags=re.S, count=1)
    m = re.search(r"(</svg>)", text)
    inject = f"<title>{tesc}</title><desc>{esc}</desc>"
    text = text[:m.start()] + inject + text[m.start():] if m else text
    atomic_write_text(p, text)

# ---------------- batch orchestration ----------------

def collect_images(target: Path) -> list[Path]:
    """All supported image files under target, sorted.

    Directory scans skip symlinks (the archive's by-title links duplicate every file);
    an explicitly passed symlinked file is dereferenced so writes never replace the link.
    """
    if target.is_file():
        if target.suffix.lower() not in IMAGE_EXTS:
            return []
        return [target.resolve() if target.is_symlink() else target]
    return [p for p in sorted(target.rglob("*"))
            if p.is_file() and not p.is_symlink() and p.suffix.lower() in IMAGE_EXTS]

class AsyncLockMap:
    """One asyncio.Lock per key (content hash): concurrent refs to identical bytes wait
    for the first VLM call instead of duplicating it now that files run in parallel."""
    def __init__(self):
        self._locks: dict = {}

    def lock_for(self, key) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

def compute_cost(tokens_in: int, tokens_out: int, price_in: float | None, price_out: float | None) -> float:
    """USD cost from per-million-token prices."""
    cost = 0.0
    if price_in is not None:
        cost += tokens_in * price_in / 1_000_000
    if price_out is not None:
        cost += tokens_out * price_out / 1_000_000
    return cost

def report(stats: Stats, out_jsonl: Path | None, price_in: float | None = None,
           price_out: float | None = None, mode: str = "applied") -> str:
    """Multi-line summary: counts, categories, tokens, optional cost and jsonl path, first errors."""
    lines = [f"mode: {mode}",
             f"processed={stats.processed} skipped={stats.skipped} failed={stats.failed} "
             f"images={stats.images} calls={stats.calls}",
             f"categories={json.dumps(stats.categories, ensure_ascii=False)}",
             f"tokens: in={stats.tokens_in} out={stats.tokens_out}"]
    if stats.budget_hit:
        lines.append("budget: reached --budget-usd; remaining images were skipped")
    if price_in is not None or price_out is not None:
        lines.append(f"cost: ${stats.cost:.4f}")
    if out_jsonl:
        lines.append(f"jsonl={out_jsonl}")
    if stats.errors:
        lines.append("errors:")
        lines += [f"  {e}" for e in stats.errors[:20]]
    return "\n".join(lines)

"""img-alt md-driver mode: in-place alt/title replacement in markdown files.

Usage:
  .venv/bin/python -m img_alt.mdcli <file.md | dir> --model deepseek-flash --lang zh-CN
      --concurrency 2 [--dry-run] [--out-jsonl alt-texts-md.jsonl] [--context-chars 400]

Image reference classes:
  - `../media/...` (local relative path): downsample/VLM pipeline, alt+title replaced in place.
  - `http://shuxueji.com/...` (dead source-site link): alt replaced with a fixed string, no VLM.
  - other external URLs: left untouched.

Idempotency: images whose current alt is already qualified are skipped; locally processed
images also carry the tool's XMP idempotency key in the media file, so a rerun reuses the
stored description instead of calling the VLM again.
"""
from __future__ import annotations

import argparse, asyncio, hashlib, json, os, re, sys, urllib.parse
from pathlib import Path

import httpx

from img_alt.core import (PACKAGE_VERSION, Stats, CircuitBreaker, atomic_write_bytes,
                          content_hash_bytes, idempotency_key_for_hash, process_image,
                          read_xmp_alt)

DEAD_ALT = "\u539f\u56fe\u4e0b\u8f7d\u5931\u8d25"
DEAD_PREFIX = "http://shuxueji.com/"
CONTEXT_CHARS = 400
PROGRESS_EVERY = 20
PLACEHOLDER_ALTS = {"img", "image", "photo", "picture", "screenshot", "placeholder",
                    "alt", "alttext", "todo", "none", "n/a",
                    "图片", "照片", "截图", "图像"}

# markdown inline image: ![alt](url "optional title")
IMG_RE = re.compile('(!)\\[([^\\]]*)\\]\\(\\s*([^)\\s]+)(?:\\s+"([^"]*)"|\\s+\'([^\']*)\')?\\s*\\)')

def is_placeholder_alt(alt: str) -> bool:
    """True for empty alt text or a label made only of placeholder words."""
    alt = alt.strip()
    if not alt or alt.lower() in PLACEHOLDER_ALTS:
        return True
    words = set(re.findall(r"[a-z]+", alt.lower()))
    return bool(words) and words <= PLACEHOLDER_ALTS

def is_qualified_alt(alt: str) -> bool:
    """True when the current alt is final: the fixed dead-link string, >=64 chars, or >=20 CJK chars.

    Empty and placeholder labels ("image", "screenshot", ...) are never final; they carry
    no information for a screen reader.
    """
    alt = alt.strip()
    if alt == DEAD_ALT:
        return True  # dead-link replacement is final; don't touch again
    if is_placeholder_alt(alt):
        return False
    cjk = sum(1 for c in alt if "\u4e00" <= c <= "\u9fff")
    return cjk >= 20 or len(alt) >= 64

def _flatten_ws(s: str) -> str:
    """Real newlines/CR -> space, collapse runs of whitespace (P1-9)."""
    return re.sub(r"\s+", " ", s.replace("\r", " ").replace("\n", " ")).strip()

def escape_alt(s: str) -> str:
    """Flatten newlines and escape ']' so the alt stays single-line valid markdown."""
    return _flatten_ws(s).replace("]", "\\]")

def escape_title(s: str) -> str:
    """Flatten newlines and backslash-escape double quotes for the markdown inline-title form."""
    return _flatten_ws(s).replace('"', '\\"')

def resolve_local(md_path: Path, url: str) -> Path | None:
    """Resolve a relative image URL against the md file; None when missing on disk."""
    p = (md_path.parent / urllib.parse.unquote(url)).resolve()
    return p if p.is_file() else None

def replacement_text(url: str, title: str, alt: str) -> str:
    """Rebuild the ![alt](url "title") reference with the new alt/title."""
    if title:
        return '![{a}]({u} "{t}")'.format(a=escape_alt(alt), u=url, t=escape_title(title))
    return '![{a}]({u})'.format(a=escape_alt(alt), u=url)

def atomic_write(path: Path, text: str) -> None:
    """Temp-file + os.replace so an interrupted run never leaves a half-written md.

    Bytes, not text mode: the decoded string already carries the file's original
    CRLF/LF and BOM, and text-mode newline translation would rewrite them.
    """
    atomic_write_bytes(path, text.encode("utf-8"))

async def process_md_file(md_path: Path, *, model: str, lang: str, base_url: str, api_key: str,
                          sem: asyncio.Semaphore, stats: Stats, no_write: bool = False,
                          client: httpx.AsyncClient, out: Path | None,
                          context_chars: int = CONTEXT_CHARS,
                          breaker: "CircuitBreaker | None" = None,
                          failures=None, preview_path: Path | None = None,
                          cache: dict | None = None,
                          out_lock: asyncio.Lock | None = None,
                          resume: dict | None = None,
                          cache_locks=None,
                          on_ref_done=None,
                          xmp_mode: str = "always",
                          mermaid_dir: Path | None = None,
                          write_mermaid_files: bool = True,
                          budget_usd: float | None = None,
                          price_in: float | None = None,
                          price_out: float | None = None,
                          max_alt_chars: int | None = None,
                          force: bool = False,
                          empty_alt: str = "fill",
                          timeout: float = 120,
                          temperature: float = 0.2,
                          collect: list | None = None) -> bool:
    """Returns True when the file was (or in no-write: would be) rewritten.

    out_lock:     serialises jsonl appends across files running in parallel.
    resume:       content-hash -> record loaded from an existing --out-jsonl, so reruns
                  with --xmp=never (no image-side cache) still skip paid VLM calls.
    cache_locks:  AsyncLockMap; concurrent refs to identical content wait for one call.
    on_ref_done:  progress callback fired after every image reference (sync, throttled by caller).
    xmp_mode:     "never" rewrites the markdown but leaves every image byte untouched.
    force:        ignore already-qualified alt text, XMP reuse and the jsonl resume cache.
    empty_alt:    "fill" (default) processes empty/placeholder alt; "skip" leaves them alone.
    collect:      when set, append this file's records to the list instead of writing jsonl.
    """
    # Decode bytes explicitly: Path.read_text() uses the locale and universal newlines,
    # which would turn CRLF into LF and rewrite the file on the next save.
    text = md_path.read_bytes().decode("utf-8", errors="ignore")
    refs = list(IMG_RE.finditer(text))
    if not refs:
        stats.skipped += 1
        return False
    edits = []  # (start, end, new_text, record)

    async def handle(m):
        """Process one image reference: dead-link fix, XMP reuse, jsonl resume, or a VLM call."""
        url = m.group(3).strip()
        old_alt = (m.group(2) or "").strip()
        try:
            async with sem:
                if breaker is not None and breaker.tripped:
                    return
                if empty_alt == "skip" and is_placeholder_alt(old_alt):
                    stats.skipped += 1
                    return
                if not force and is_qualified_alt(old_alt):
                    stats.skipped += 1
                    return
                if url.startswith(DEAD_PREFIX):
                    new = replacement_text(url, "", DEAD_ALT)
                    rec = {"path": str(md_path), "image": url, "kind": "dead-link",
                           "title": "", "description": DEAD_ALT, "model": "none",
                           "tokens": {"in": 0, "out": 0},
                           "sha256_before": None, "sha256_after": None, "xmp_written": False}
                    stats.processed += 1
                    stats.categories["dead-link"] = stats.categories.get("dead-link", 0) + 1
                    edits.append((m.start(), m.end(), new, rec))
                    return
                if re.match(r"^https?://", url):
                    stats.skipped += 1  # external image: untouched
                    return
                img = resolve_local(md_path, url)
                if img is None:
                    stats.failed += 1
                    err = f"{md_path}: missing local image {url}"
                    stats.errors.append(err)
                    if failures is not None:
                        failures.add(md_path, url, err)
                    return

                raw = img.read_bytes()
                sha_before = hashlib.sha256(raw).hexdigest()
                h = content_hash_bytes(raw, img.suffix)
                idem = idempotency_key_for_hash(h)
                key, desc, _, title = read_xmp_alt(raw)

                if not force and desc and key == idem and title:
                    rec = {"path": str(md_path), "image": url, "kind": "xmp-reuse", "title": title,
                           "description": desc, "model": "xmp-reuse", "tokens": {"in": 0, "out": 0},
                           "hash": h, "sha256_before": sha_before, "sha256_after": sha_before,
                           "xmp_written": False}
                else:
                    async def obtain() -> dict | None:
                        cached = cache.get(h) if cache is not None else None
                        if cached is not None:
                            return {"path": str(md_path), "image": url, "kind": "dedupe",
                                    "title": cached.get("title", ""),
                                    "description": cached["description"], "model": cached.get("model"),
                                    "tokens": {"in": 0, "out": 0}, "hash": h}
                        if not force and resume and h in resume:
                            r = resume[h]
                            return {"path": str(md_path), "image": url, "kind": "resume",
                                    "title": r.get("title", ""), "description": r["description"],
                                    "model": r.get("model"), "tokens": {"in": 0, "out": 0}, "hash": h}
                        pos = m.start()
                        context = text[max(0, pos - context_chars):pos] + " " + text[m.end():m.end() + context_chars]
                        try:
                            vrec = await process_image(img, out_dir=img.parent, lang=lang, model=model,
                                                       base_url=base_url, api_key=api_key, context=context,
                                                       stats=stats, no_write=no_write, client=client,
                                                       cache=cache, breaker=breaker, xmp_mode=xmp_mode,
                                                       mermaid_dir=mermaid_dir,
                                                       write_mermaid_files=write_mermaid_files,
                                                       budget_usd=budget_usd, price_in=price_in,
                                                       price_out=price_out, max_alt_chars=max_alt_chars,
                                                       force=force, timeout=timeout,
                                                       temperature=temperature)
                        except Exception as e:
                            stats.failed += 1
                            err = f"{img}: {e}"
                            stats.errors.append(err)
                            if failures is not None:
                                failures.add(md_path, url, e)
                            return None
                        if not vrec:
                            return None
                        if cache is not None:
                            cache[h] = {"title": vrec.get("title", ""), "description": vrec["description"],
                                        "model": vrec.get("model")}
                            if vrec.get("mermaid"):
                                cache[h]["mermaid"] = vrec["mermaid"]
                        return {"path": str(md_path), "image": url, "kind": "vlm",
                                "title": vrec.get("title", ""), "description": vrec.get("description", ""),
                                "model": vrec.get("model"), "tokens": vrec.get("tokens", {"in": 0, "out": 0}),
                                "hash": vrec.get("hash", h),
                                "sha256_before": vrec.get("sha256_before", sha_before),
                                "sha256_after": vrec.get("sha256_after", sha_before),
                                "xmp_written": vrec.get("xmp_written", False)}
                    if cache_locks is not None:
                        async with cache_locks.lock_for(h):
                            rec = await obtain()
                    else:
                        rec = await obtain()
                    if rec is None:
                        return
                    rec.setdefault("sha256_before", sha_before)
                    rec.setdefault("xmp_written", False)
                    rec.setdefault("sha256_after", sha_before)
                new = replacement_text(url, rec["title"], rec["description"])
                edits.append((m.start(), m.end(), new, rec))
        finally:
            stats.images += 1
            if on_ref_done is not None:
                on_ref_done()

    results = await asyncio.gather(*(handle(m) for m in refs), return_exceptions=True)  # P1-14
    for r in results:
        if isinstance(r, Exception):
            stats.failed += 1
            stats.errors.append(f"{md_path}: {r}")
            if failures is not None:
                failures.add(md_path, "", r)
    if not edits:
        return False
    if not no_write:
        new_text = text
        for start, end, new, _ in sorted(edits, key=lambda e: -e[0]):
            new_text = new_text[:start] + new + new_text[end:]
        atomic_write(md_path, new_text)
    ordered = [rec for _, _, _, rec in sorted(edits, key=lambda e: e[0])]
    if collect is not None:
        collect.extend(ordered)
        return True
    dest = preview_path or out
    if dest:
        payload = "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in ordered)
        if out_lock is not None:
            async with out_lock:
                with open(dest, "a", encoding="utf-8") as f:
                    f.write(payload)
        else:
            with open(dest, "a", encoding="utf-8") as f:
                f.write(payload)
    return True

def main(argv=None):
    """CLI entry for legacy md-driver mode (kept as an alias of the unified img-alt command)."""
    ap = argparse.ArgumentParser(prog="img-alt-md", description="md-driver mode: in-place alt/title replacement")
    ap.add_argument("target", help="markdown file or directory (recursive)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--lang", default="zh-CN")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--context-chars", type=int, default=CONTEXT_CHARS)
    ap.add_argument("--out-jsonl", default="alt-texts-md.jsonl")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-files", type=int, default=None, help="process at most N md files")
    ap.add_argument("--max-images", type=int, default=None, help="accepted for CLI parity (md refs are bounded by the files)")
    ap.add_argument("--limit", type=int, default=None, help="deprecated alias of --max-files")
    ap.add_argument("--xmp", choices=("auto", "always", "never"), default="auto")
    ap.add_argument("--mermaid-dir", default=None)
    ap.add_argument("--no-mermaid", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run images even when alt/XMP says they are done")
    ap.add_argument("--empty-alt", choices=("fill", "skip"), default="fill",
                    help="fill empty/placeholder alt text (default) or leave them alone")
    ap.add_argument("--timeout", type=float, default=120, help="per-request HTTP timeout seconds")
    ap.add_argument("--temperature", type=float, default=0.2, help="VLM sampling temperature")
    ap.add_argument("-y", "--yes", action="store_true", help="skip the spend-confirmation prompt")
    ap.add_argument("--version", action="version", version=f"%(prog)s {PACKAGE_VERSION}")
    args = ap.parse_args(argv)

    base_url = os.environ.get("IMGL_AT_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    api_key = os.environ.get("IMGL_AT_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not (base_url and api_key):
        print("error: set IMGL_AT_BASE_URL/IMGL_AT_API_KEY (or OPENAI_BASE_URL/OPENAI_API_KEY)", file=sys.stderr)
        sys.exit(2)

    if args.limit is not None:
        print("warning: --limit is deprecated; use --max-files", file=sys.stderr)
        if args.max_files is None:
            args.max_files = args.limit

    target = Path(args.target).expanduser()
    from img_alt import cli
    files = cli.collect_md(target)
    if args.max_files is not None:
        files = files[:args.max_files]
    if not files:
        print("no markdown files found")
        return

    ns = argparse.Namespace(context=None, model=args.model, lang=args.lang,
                            no_write=args.dry_run, out_jsonl=args.out_jsonl,
                            concurrency=args.concurrency, context_chars=args.context_chars,
                            xmp=args.xmp, mermaid_dir=args.mermaid_dir,
                            no_mermaid=args.no_mermaid, budget_usd=None,
                            price_in=None, price_out=None, max_alt_chars=None,
                            force=args.force, empty_alt=args.empty_alt,
                            timeout=args.timeout, temperature=args.temperature,
                            yes=args.yes, plan=False)
    if not cli.confirm_spend(ns, len(files), 0):
        print("aborted; no VLM calls were made")
        return
    sys.exit(cli.run_md(files, ns, base_url, api_key, [target]))

if __name__ == "__main__":
    main()

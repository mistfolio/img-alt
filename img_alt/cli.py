"""img-alt - one command, auto-dispatched by input type.

Target forms:
  .md file or dir containing .md -> md pipeline (in-place alt/title replacement,
      context auto-injected from surrounding text)
  image file / image directory -> gallery pipeline (XMP + jsonl)
  mixed directory -> md files via md pipeline, images via gallery pipeline

Run modes:
  (default)      call the VLM, write alt texts into md/images, append jsonl
  --plan         free local scan only: counts, dedupe estimate, cost estimate - no VLM calls
  --no-write     call the VLM but only produce a preview jsonl + first 3 diffs; writes nothing
  --dry-run      alias of --no-write (prints a reminder that it still calls the model and costs money)

Failures go to failures.jsonl (path/image/error/at). Exit code is 1 when any item failed.
SIGINT/SIGTERM print a summary and exit 1; rerun the same command to resume.

Since 0.8: markdown files run concurrently under one shared semaphore, directory scans skip
symlinks, --xmp=never leaves image bytes untouched (gallery writes sidecar JSON), jsonl
records carry sha256_before/sha256_after/xmp_written, --max-files/--max-images split the old
--limit, and an optional ~/.config/img-alt/config.toml supplies defaults.
"""
from __future__ import annotations

# legacy gallery-context loader kept for --context-dir
import urllib.parse

def load_context_for(path, ctx_dir, before, after):
    if not ctx_dir:
        return ""
    doc = Path(ctx_dir) / f"{path.parent.name}.md"
    if not doc.exists():
        return ""
    text = doc.read_text(errors="ignore")
    name = path.name
    candidates = [name]
    for cand in (urllib.parse.unquote(name), urllib.parse.quote(name)):
        if cand not in candidates:
            candidates.append(cand)
    for cand in candidates:
        idx = text.find(cand)
        if idx >= 0:
            return text[max(0, idx - before):idx + len(cand) + after]
    return ""



import argparse, asyncio, json, os, re, signal, sys, time

from pathlib import Path

from img_alt.core import (Stats, AsyncLockMap, CircuitBreaker, PACKAGE_VERSION, collect_images,
                          compute_cost, file_hash, make_http_client, process_image, report)
from img_alt import mdcli

PLACEHOLDER_RE = re.compile(r"<\s*(PLACEHOLDER|image|IMG)\s*>", re.IGNORECASE)

def parse_context(s):
    """Split --context at the placeholder; returns (before, after) or None if absent."""
    m = PLACEHOLDER_RE.search(s)
    if not m:
        return None
    return s[:m.start()].strip(), s[m.end():].strip()

def collect_md(target):
    """Markdown files for a target.

    Directory scans skip symlinks: the Douyin archive's notes/by-title/*.md links point at
    notes/<id>/note.md, so following them doubled every file. An explicitly passed symlinked
    file is dereferenced, otherwise atomic writes would replace the link with a regular file.
    """
    if target.is_file():
        if target.suffix != ".md":
            return []
        return [target.resolve() if target.is_symlink() else target]
    return sorted(p for p in target.rglob("*.md")
                  if p.is_file() and not p.is_symlink() and not p.name.endswith(".tmp-imgalt"))

def dedupe_paths(paths):
    """Drop paths that resolve to the same file, keeping the first spelling in sorted order."""
    seen, out = set(), []
    for p in paths:
        key = p.resolve()
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return sorted(out)

def load_jsonl_hashes(path: Path | None) -> dict:
    """content-hash -> record from an existing out-jsonl, for resume without XMP (P1-9)."""
    recs: dict = {}
    if path is None or not path.exists():
        return recs
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            h = rec.get("hash")
            if h and rec.get("description"):
                recs.setdefault(h, rec)
    return recs

CONFIG_KEYS = {"model", "lang", "concurrency", "price_in", "price_out", "context_chars",
               "xmp", "mermaid_dir", "no_mermaid", "max_files", "max_images",
               "budget_usd", "max_alt_chars", "out_jsonl", "base_url", "api_key",
               "force", "empty_alt", "timeout", "temperature"}

def load_config(path: str | None = None) -> dict:
    """Optional ~/.config/img-alt/config.toml (CLI > config > environment)."""
    p = Path(path).expanduser() if path else Path(
        os.environ.get("IMGL_AT_CONFIG", str(Path.home() / ".config" / "img-alt" / "config.toml")))
    if not p.is_file():
        return {}
    try:
        import tomllib
        cfg = tomllib.loads(p.read_text())
    except Exception as e:
        print(f"warning: cannot read config {p}: {e}", file=sys.stderr)
        return {}
    normalized = {k.replace("-", "_"): v for k, v in cfg.items()}
    unknown = set(normalized) - CONFIG_KEYS
    if unknown:
        print(f"warning: ignoring unknown config keys in {p}: {', '.join(sorted(unknown))}",
              file=sys.stderr)
    return {k: v for k, v in normalized.items() if k in CONFIG_KEYS}

class FailureLedger:
    """Append-only failures.jsonl: every failure carries path/image/error/at (P0-5)."""
    def __init__(self, path: Path | None):
        self.path = path
        self.n = 0
    def add(self, path, image, error):
        self.n += 1
        if self.path is None:
            return
        rec = {"path": str(path), "image": image, "error": str(error)[:500],
               "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    def flush_errors(self, stats: Stats):
        for e in stats.errors:
            self.add(e.split(":", 1)[0], "", e)

def install_signal_handlers():
    """SIGINT/SIGTERM -> raise SystemExit(130-ish) with a friendly summary, no traceback (P0-5)."""
    state = {"stop": False}
    def handler(signum, frame):
        if state["stop"]:
            raise KeyboardInterrupt
        state["stop"] = True
        print(f"\nreceived signal {signum}: stopping after current tasks... "
              f"(rerun the same command to resume)", file=sys.stderr)
        raise SystemExit(1)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, handler)
    return state

def confirm_spend(args, n_md: int, n_img: int) -> bool:
    """Ask before a run that calls the paid VLM. Non-TTY automation is never blocked."""
    if getattr(args, "yes", False) or getattr(args, "plan", False):
        return True
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return True
    print(f"about to call the VLM: md_files={n_md} gallery_images={n_img} "
          f"concurrency={getattr(args, 'concurrency', '?')}", file=sys.stderr)
    print("cost depends on the model and prices; run --plan for a free estimate, "
          "or pass --yes to skip this prompt.", file=sys.stderr)
    try:
        answer = input("Proceed? [y/N] ")
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")

def main(argv=None):
    """Unified entry: parse args, then dispatch by target type (md / gallery / mixed)."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    pre_args, _ = pre.parse_known_args(argv)
    cfg = load_config(pre_args.config)

    ap = argparse.ArgumentParser(
        prog="img-alt",
        description="One command for image alt-texts: markdown in-place replacement, or image "
                    "gallery (XMP + jsonl) - dispatched automatically by input type.")
    ap.add_argument("target", nargs="+", help=".md file(s), image file(s), or directory (recursive)")
    ap.add_argument("--model", default=None, help="VLM model name (required unless set in the config)")
    ap.add_argument("--lang", default=None,
                    help="output language, e.g. zh-CN (md mode default zh-CN, gallery default auto)")
    ap.add_argument("--context", default=None,
                    help="single-image context: 'before <PLACEHOLDER> after' - the placeholder "
                         "marks where the image sits in the prose; md inputs auto-inject context "
                         "and ignore this flag")
    ap.add_argument("--concurrency", type=int, default=2,
                    help="parallel VLM calls (default 2, matches the long-run README)")
    ap.add_argument("--out-jsonl", default=None,
                    help="jsonl output (default: alt-texts-md.jsonl for md input, alt-texts.jsonl for images)")
    ap.add_argument("--limit", type=int, default=None,
                    help="DEPRECATED: process at most N of both lists; use --max-files / --max-images")
    ap.add_argument("--max-files", type=int, default=None, help="process at most N markdown files")
    ap.add_argument("--max-images", type=int, default=None, help="process at most N gallery images")
    ap.add_argument("--xmp", choices=("auto", "always", "never"), default="auto",
                    help="write XMP into images: auto/always (default) or never (bytes untouched; "
                         "gallery gets <stem>.img-alt.json sidecars)")
    ap.add_argument("--mermaid-dir", default=None,
                    help="directory for process-diagram .mmd files (default: beside the image)")
    ap.add_argument("--no-mermaid", action="store_true", help="do not write .mmd companions at all")
    ap.add_argument("--budget-usd", type=float, default=None,
                    help="stop calling the VLM once the estimated run cost reaches this value")
    ap.add_argument("--max-alt-chars", type=int, default=None, help="hard cap on alt description length")
    ap.add_argument("--force", action="store_true",
                    help="re-run images even when the current alt / XMP idempotency key says done")
    ap.add_argument("--empty-alt", choices=("fill", "skip"), default="fill",
                    help="fill empty/placeholder alt text (default) or leave them alone")
    ap.add_argument("--timeout", type=float, default=120, help="per-request HTTP timeout seconds")
    ap.add_argument("--temperature", type=float, default=0.2, help="VLM sampling temperature")
    ap.add_argument("-y", "--yes", action="store_true", help="skip the spend-confirmation prompt")
    ap.add_argument("--version", action="version", version=f"%(prog)s {PACKAGE_VERSION}")
    ap.add_argument("--price-in", type=float, default=None, help="USD per million input tokens")
    ap.add_argument("--price-out", type=float, default=None, help="USD per million output tokens")
    ap.add_argument("--plan", action="store_true",
                    help="free local scan: reference/unique-content/call/cost estimates, no VLM calls")
    ap.add_argument("--no-write", action="store_true",
                    help="call the VLM but only produce a preview jsonl + first 3 diffs, write nothing")
    ap.add_argument("--dry-run", action="store_true",
                    help="alias of --no-write (WARNING: still calls the model and costs money)")
    ap.add_argument("--context-dir", default=None, help="(legacy) dir of <id>.md docs for gallery context")
    ap.add_argument("--context-before", type=int, default=0, help="(legacy)")
    ap.add_argument("--context-after", type=int, default=0, help="(legacy)")
    ap.add_argument("--context-chars", type=int, default=mdcli.CONTEXT_CHARS, help="(legacy) md context radius")
    ap.add_argument("--config", default=pre_args.config,
                    help="config file (default ~/.config/img-alt/config.toml)")
    cli_cfg = {k: v for k, v in cfg.items() if k not in {"base_url", "api_key"}}
    if cli_cfg:
        ap.set_defaults(**cli_cfg)
    args = ap.parse_args(argv)

    if not args.model:
        ap.error("--model is required (or set model = \"...\" in the config file)")
    if args.xmp not in {"auto", "always", "never"}:
        ap.error(f"--xmp must be auto|always|never (config gave {args.xmp!r})")
    if args.empty_alt not in {"fill", "skip"}:
        ap.error(f"--empty-alt must be fill|skip (config gave {args.empty_alt!r})")

    base_url = cfg.get("base_url") or os.environ.get("IMGL_AT_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    api_key = cfg.get("api_key") or os.environ.get("IMGL_AT_API_KEY") or os.environ.get("OPENAI_API_KEY")

    if args.limit is not None:
        print("warning: --limit is deprecated; use --max-files and/or --max-images "
              "(it still limits both lists for now)", file=sys.stderr)
        if args.max_files is None:
            args.max_files = args.limit
        if args.max_images is None:
            args.max_images = args.limit

    if args.mermaid_dir:
        args.mermaid_dir = Path(args.mermaid_dir).expanduser()

    targets = [Path(t).expanduser() for t in args.target]
    missing = [t for t in targets if not t.exists()]
    if missing:
        for t in missing:
            print(f"error: no such target: {t}", file=sys.stderr)
        sys.exit(2)

    mds = []
    imgs = []
    for t in targets:
        mds += collect_md(t)
        imgs += collect_images(t)
    mds = dedupe_paths(mds)
    imgs = dedupe_paths(imgs)
    if args.max_files is not None:
        mds = mds[:args.max_files]
    if args.max_images is not None:
        imgs = imgs[:args.max_images]
    if not mds and not imgs:
        print("no markdown or image files found"); return

    if args.plan:
        run_plan(mds, imgs, args)
        return

    if args.dry_run:
        args.no_write = True
        print("NOTE: --dry-run is an alias of --no-write: it still calls the model and "
              "costs real money. Use --plan for a free estimate.", file=sys.stderr)
    if not (base_url and api_key):
        print("error: set IMGL_AT_BASE_URL/IMGL_AT_API_KEY (or OPENAI_BASE_URL/OPENAI_API_KEY)", file=sys.stderr)
        sys.exit(2)
    if args.budget_usd is not None and args.price_in is None and args.price_out is None:
        print("warning: --budget-usd needs --price-in/--price-out; estimated cost stays 0",
              file=sys.stderr)
    if not confirm_spend(args, len(mds), len(imgs)):
        print("aborted; no VLM calls were made", file=sys.stderr)
        return
    if args.mermaid_dir and not args.no_write:
        args.mermaid_dir.mkdir(parents=True, exist_ok=True)

    install_signal_handlers()
    exit_code = 0
    md_out = gallery_out = args.out_jsonl
    if mds and imgs and args.out_jsonl:
        p = Path(args.out_jsonl)
        gallery_out = p.with_name(p.stem + "-gallery" + p.suffix)
        print(f"note: mixed input; md records -> {p}, gallery records -> {gallery_out}",
              file=sys.stderr)
    if mds:
        args.out_jsonl = md_out
        exit_code |= run_md(mds, args, base_url, api_key, targets)
    if imgs:
        args.out_jsonl = gallery_out
        exit_code |= run_gallery(imgs, args, base_url, api_key, targets)
    sys.exit(exit_code)


# ---------------- --plan (P0-4) ----------------

def run_plan(mds, imgs, args):
    """Free local scan: counts + dedupe/cost estimate, never calls the model."""
    print(f"img-alt v{PACKAGE_VERSION} plan (local scan only, no model calls)")
    est_tokens_in, est_tokens_out = 900, 220  # typical per-image VLM usage
    plan_lines = []
    force = getattr(args, "force", False)

    if mds:
        total_refs = 0; qualified = 0; dead = 0; external = 0; missing = 0; content_hashes = set()
        empty_alt = getattr(args, "empty_alt", "fill")
        for md in mds:
            text = md.read_bytes().decode("utf-8", errors="ignore")
            for m in mdcli.IMG_RE.finditer(text):
                total_refs += 1
                url = m.group(3).strip()
                old_alt = (m.group(2) or "").strip()
                if empty_alt == "skip" and mdcli.is_placeholder_alt(old_alt):
                    qualified += 1; continue
                if not force and mdcli.is_qualified_alt(old_alt):
                    qualified += 1; continue
                if url.startswith(mdcli.DEAD_PREFIX):
                    dead += 1; continue
                if re.match(r"^https?://", url):
                    external += 1; continue
                img = mdcli.resolve_local(md, url)
                if img is None:
                    missing += 1; continue
                content_hashes.add(file_hash(img))
        need = total_refs - qualified - dead - external
        plan_lines.append(
            f"md: files={len(mds)} refs={total_refs} already-qualified={qualified} "
            f"dead-link={dead} external-skip={external} missing={missing}")
        plan_lines.append(
            f"md calls: unique-content={len(content_hashes)} refs-needing-work={need} "
            f"dedupe saves {max(0, need - len(content_hashes))} calls")
        est_calls = len(content_hashes)
    else:
        est_calls = 0

    if imgs:
        unique = {}
        decorative = 0
        for p in imgs:
            from img_alt.core import is_decorative_image
            if is_decorative_image(p) and not force:
                decorative += 1
            unique.setdefault(file_hash(p), p)
        plan_lines.append(
            f"gallery: images={len(imgs)} unique-content={len(unique)} duplicates={len(imgs)-len(unique)} "
            f"decorative-local-skip={decorative}")
        plan_lines.append(f"gallery calls (after dedupe+decorative): ~{max(0, len(unique) - decorative)}")
        est_calls += max(0, len(unique) - decorative)

    cost = compute_cost(est_calls * est_tokens_in, est_calls * est_tokens_out, args.price_in, args.price_out)
    plan_lines.append(f"estimated VLM calls: {est_calls}")
    if args.price_in is not None or args.price_out is not None:
        plan_lines.append(f"estimated cost (in~{est_tokens_in}/out~{est_tokens_out} tokens per call): ${cost:.2f}")
    else:
        plan_lines.append("pass --price-in/--price-out for a cost estimate")
    print("\n".join(plan_lines))

def default_jsonl(args, targets, kind):
    """Explicit --out-jsonl wins; else single-file target -> beside the file, dir target -> dir root."""
    if args.out_jsonl:
        return Path(args.out_jsonl)
    first = targets[0]
    base = first.parent if first.is_file() else first
    name = "alt-texts-md.jsonl" if kind == "md" else "alt-texts.jsonl"
    return base / name

def run_md(mds, args, base_url, api_key, targets) -> int:
    """Markdown pipeline: in-place alt/title replacement; returns exit code.

    All files run as concurrent tasks sharing one Semaphore(args.concurrency); every image
    reference across every file competes for the same slots. Records are committed to jsonl
    in input-file order (and reference order inside a file), so output is reproducible even
    though files finish out of order.
    """
    if args.context:
        print("note: --context applies to image inputs only; md mode auto-injects context from "
              "surrounding text", file=sys.stderr)
    out = None if args.no_write else default_jsonl(args, targets, "md")
    failures = FailureLedger(None if args.no_write else default_jsonl(args, targets, "md").with_name("failures-md.jsonl"))
    stats = Stats()
    breaker = CircuitBreaker(20)
    preview_path = default_jsonl(args, targets, "md").with_name("preview-md.jsonl") if args.no_write else None
    if preview_path and preview_path.exists():
        preview_path.unlink()
    resume = {} if (args.no_write or args.force) else load_jsonl_hashes(out)
    if resume:
        print(f"resume: {len(resume)} content hashes found in {out}", file=sys.stderr)
    cache: dict = {}
    cache_locks = AsyncLockMap()
    dest = preview_path or out

    async def run():
        sem = asyncio.Semaphore(args.concurrency)
        out_lock = asyncio.Lock()
        state = {"files": 0}
        last = {"t": 0.0}
        pending: dict[int, list] = {}
        next_idx = 0

        def progress(force: bool = False):
            now = time.monotonic()
            if not force and now - last["t"] < 2.0:
                return
            last["t"] = now
            print(f"progress: files={state['files']}/{len(mds)} images={stats.images} "
                  f"calls={stats.calls} skipped={stats.skipped} failed={stats.failed}",
                  file=sys.stderr)

        async def write_records(records: list):
            if dest is None or not records:
                return
            payload = "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records)
            async with out_lock:
                with open(dest, "a", encoding="utf-8") as f:
                    f.write(payload)

        async def commit_ready():
            nonlocal next_idx
            while next_idx in pending:
                await write_records(pending.pop(next_idx))
                next_idx += 1

        async def flush_pending():
            """After a breaker stop, keep records of files that did finish, in index order."""
            nonlocal next_idx
            for idx in sorted(pending):
                await write_records(pending.pop(idx))
            next_idx = len(mds)

        async with make_http_client(base_url, args.timeout) as client:
            async def one(md, idx):
                records: list = []
                try:
                    await mdcli.process_md_file(md, model=args.model,
                        lang=args.lang or "zh-CN", base_url=base_url, api_key=api_key,
                        sem=sem, stats=stats, no_write=args.no_write, client=client,
                        out=None, context_chars=args.context_chars, breaker=breaker,
                        failures=failures, preview_path=None, cache=cache,
                        cache_locks=cache_locks, out_lock=None, resume=resume,
                        xmp_mode=args.xmp, mermaid_dir=args.mermaid_dir,
                        write_mermaid_files=not args.no_mermaid,
                        budget_usd=args.budget_usd, price_in=args.price_in,
                        price_out=args.price_out, max_alt_chars=args.max_alt_chars,
                        force=args.force, empty_alt=args.empty_alt,
                        timeout=args.timeout, temperature=args.temperature,
                        collect=records, on_ref_done=progress)
                except Exception as e:
                    stats.failed += 1
                    stats.errors.append(f"{md}: {e}")
                    failures.add(md, "", e)
                pending[idx] = records
                state["files"] += 1
                progress()

            tasks = {asyncio.create_task(one(md, i)): i for i, md in enumerate(mds)}
            for fut in asyncio.as_completed(tasks):
                await fut
                await commit_ready()
                if breaker.tripped:
                    print(f"CIRCUIT BREAKER: {breaker.consecutive} consecutive client errors "
                          f"(last: {breaker.last_error}). Stopping - progress saved; fix the "
                          f"key/model and rerun the same command to resume.", file=sys.stderr)
                    for t in tasks:
                        if not t.done():
                            t.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    break
            await commit_ready()
            await flush_pending()
    asyncio.run(run())
    failures.flush_errors(stats)
    stats.cost = compute_cost(stats.tokens_in, stats.tokens_out, args.price_in, args.price_out)
    mode = "no-write (preview only)" if args.no_write else "applied"
    print(f"md mode {mode}: files={len(mds)} images={stats.images} calls={stats.calls}")
    print(report(stats, out if (stats.processed and out) else None, args.price_in, args.price_out, mode=mode))
    return 1 if stats.failed else 0

def run_gallery(imgs, args, base_url, api_key, targets) -> int:
    """Gallery pipeline: per-image XMP + jsonl export; returns exit code."""
    if not imgs:
        return 0
    if args.context:
        ctx = parse_context(args.context)
        if ctx is None:
            print("warning: --context has no <PLACEHOLDER> marker; using full string as context",
                  file=sys.stderr)
            ctx_text = args.context
        else:
            ctx_text = " ".join(x for x in ctx if x)
    else:
        ctx_text = ""
    out = None if args.no_write else default_jsonl(args, targets, "gallery")
    failures = FailureLedger(None if args.no_write else default_jsonl(args, targets, "gallery").with_name("failures.jsonl"))
    preview_path = default_jsonl(args, targets, "gallery").with_name("preview.jsonl") if args.no_write else None
    if preview_path and preview_path.exists():
        preview_path.unlink()
    stats = Stats()
    breaker = CircuitBreaker(20)
    cache: dict = {}  # content-hash -> result (P0-6)
    cache_locks = AsyncLockMap()
    resume_hashes = set() if args.force else set(load_jsonl_hashes(out))  # processed earlier
    written_hashes: set = set()                  # already has a jsonl line in this run
    if resume_hashes:
        print(f"resume: {len(resume_hashes)} already-processed images found in {out}", file=sys.stderr)

    dest = preview_path or out

    async def run():
        sem = asyncio.Semaphore(args.concurrency)
        out_lock = asyncio.Lock()
        done_count = {"n": 0}
        pending: dict[int, dict | None] = {}
        next_idx = 0

        async def write_record(rec):
            if not rec or dest is None:
                return
            if rec.get("hash") in written_hashes:
                return
            written_hashes.add(rec.get("hash"))
            payload = json.dumps(rec, ensure_ascii=False) + "\n"
            async with out_lock:
                with open(dest, "a", encoding="utf-8") as f:
                    f.write(payload)
            done_count["n"] += 1
            if done_count["n"] % 25 == 0:
                print(f"progress: images={stats.images}/{len(imgs)} calls={stats.calls} "
                      f"processed={stats.processed} skipped={stats.skipped} "
                      f"failed={stats.failed} tokens: in={stats.tokens_in} "
                      f"out={stats.tokens_out}", file=sys.stderr)

        async def commit_ready():
            nonlocal next_idx
            while next_idx in pending:
                await write_record(pending.pop(next_idx))
                next_idx += 1

        async def flush_pending():
            nonlocal next_idx
            for idx in sorted(pending):
                await write_record(pending.pop(idx))
            next_idx = len(imgs)

        async with make_http_client(base_url, args.timeout) as client:
            async def one(p, idx):
                async with sem:
                    stats.images += 1
                    if breaker.tripped:
                        pending[idx] = None
                        return
                    h = file_hash(p)
                    async with cache_locks.lock_for(h):
                        if h in resume_hashes:
                            stats.skipped += 1
                            pending[idx] = None
                            return
                        ctx = ctx_text
                        if not ctx and args.context_dir:
                            ctx = load_context_for(p, args.context_dir, args.context_before, args.context_after)
                        try:
                            rec = await process_image(p, out_dir=p.parent, lang=args.lang or "auto",
                                                      model=args.model, base_url=base_url, api_key=api_key,
                                                      context=ctx, stats=stats, no_write=args.no_write,
                                                      client=client, cache=cache, breaker=breaker,
                                                      xmp_mode=args.xmp,
                                                      write_sidecar=(args.xmp == "never"),
                                                      mermaid_dir=args.mermaid_dir,
                                                      write_mermaid_files=not args.no_mermaid,
                                                      budget_usd=args.budget_usd,
                                                      price_in=args.price_in, price_out=args.price_out,
                                                      max_alt_chars=args.max_alt_chars,
                                                      force=args.force, timeout=args.timeout,
                                                      temperature=args.temperature)
                        except Exception as e:  # one bad image must never kill the batch (P1-14)
                            stats.failed += 1
                            stats.errors.append(f"{p}: {e}")
                            failures.add(p, p.name, e)
                            pending[idx] = None
                            return
                        pending[idx] = rec

            tasks = {asyncio.create_task(one(p, i)): i for i, p in enumerate(imgs)}
            for fut in asyncio.as_completed(tasks):
                await fut
                await commit_ready()
                if breaker.tripped:
                    print(f"CIRCUIT BREAKER: {breaker.consecutive} consecutive client errors "
                          f"(last: {breaker.last_error}). Stopping - progress saved; fix the key/model "
                          f"and rerun the same command to resume.", file=sys.stderr)
                    for t in tasks:
                        if not t.done():
                            t.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    break
            await commit_ready()
            await flush_pending()
    asyncio.run(run())
    failures.flush_errors(stats)
    stats.cost = compute_cost(stats.tokens_in, stats.tokens_out, args.price_in, args.price_out)
    if args.no_write and preview_path and preview_path.exists():
        lines = preview_path.read_text().splitlines()
        print(f"--- first 3 preview diffs ({len(lines)} records in {preview_path}) ---")
        for l in lines[:3]:
            r = json.loads(l)
            print(f"  {r.get('path')}: {r.get('type')} | {r.get('description','')[:120]}")
    mode = "no-write (preview only)" if args.no_write else "applied"
    print(f"gallery mode {mode}: images={len(imgs)} calls={stats.calls}")
    print(report(stats, out if (stats.processed and out) else None, args.price_in, args.price_out, mode=mode))
    return 1 if stats.failed else 0


if __name__ == "__main__":
    main()

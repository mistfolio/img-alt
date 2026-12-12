# Changelog

## 0.8.0 - 2026-12-12

### Added
- `--force` reprocesses images even when the alt text is qualified, the XMP
  idempotency key matches, or the JSONL resume cache has the content hash.
- `--empty-alt fill|skip` controls whether `![](image.png)` is filled or treated
  as intentionally decorative.
- `--timeout` (per request) and `--temperature` for the model call.
- A TTY spend confirmation before the first paid call; `--yes` skips it. Pipes and
  CI are never blocked.
- `--version` on both the unified CLI and the legacy md driver.
- Deterministic JSONL: Markdown records follow input-file and reference order;
  gallery records follow input-image order, even when files finish concurrently.
- BOM, CRLF, and trailing-newline preservation when rewriting Markdown.
- Type-specific prompt focus for photography, engineering, process, data, and
  math images; process diagrams can emit Mermaid.
- MIT `LICENSE`, complete `pyproject.toml` metadata, `CHANGELOG.md`, and a GitHub
  Actions workflow that tests Python 3.11-3.13 and builds the wheel.
- PyPI trusted publishing from GitHub releases; no long-lived PyPI token in CI.

### Changed
- Markdown files run concurrently with one shared `--concurrency` semaphore;
  JSONL appends are serialized by a lock.
- Directory scans skip symlinks; explicitly passed symlinks are resolved and
  deduplicated.
- Markdown is read and written as UTF-8 bytes, not text mode.
- Placeholder alts (`image`, `photo`, `screenshot`, repeated labels) are never
  considered qualified.
- Packaging uses the setuptools build backend; the unused `tyro` dependency is
  gone. Only `httpx` and `Pillow` remain.

### Fixed
- `TYPE_PROMPTS` was defined but never sent to the model; the system prompt now
  includes the per-class focus text.
- The request timeout was hardcoded to 120 seconds; it is now configurable.
- Localhost endpoints bypass system proxy settings, so Ollama/LM Studio do not get a
  502 from a corporate proxy.
- `_encode_image_bytes` referenced `Image` without importing it; oversized payloads
  that need geometry reduction now resize instead of raising `NameError`.

### Earlier 0.8.0 work
- `--xmp=never` sidecars (`<stem>.img-alt.json`), JSONL provenance fields
  (`sha256_before`, `sha256_after`, `xmp_written`), `--max-files`,
  `--max-images`, `--mermaid-dir`, progress lines, JSONL resume, TOML config,
  `--budget-usd`, and `--max-alt-chars`.

## 0.7.0

- XMP embedding for JPEG, PNG, SVG, and other containers; md-driver mode.

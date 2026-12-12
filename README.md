# img-alt

[![PyPI](https://img.shields.io/pypi/v/img-alt.svg)](https://pypi.org/project/img-alt/)
[![CI](https://github.com/mistfolio/img-alt/actions/workflows/ci.yml/badge.svg)](https://github.com/mistfolio/img-alt/actions/workflows/ci.yml)

One command for image alt-texts: VLM-generated short title + alt text, either written
in-place into markdown or into image XMP metadata + jsonl — picked automatically from
the input type.

Source: https://github.com/mistfolio/img-alt

## Install

```bash
python -m pip install img-alt      # Python 3.11+
img-alt --version
```

From a checkout: `python -m pip install .` (or `uv pip install .`). Only `httpx` and
`Pillow` are required.

## Quick Start (v0.8.0)

```bash
export IMGL_AT_BASE_URL=https://api.example.com/v1   # or OPENAI_BASE_URL
export IMGL_AT_API_KEY=sk-...                        # or OPENAI_API_KEY

# 1. Always start with a free local estimate (no model calls, no cost):
img-alt w/ --model deepseek-flash --plan
img-alt media/img/ --model deepseek-flash --plan --price-in 0.27 --price-out 1.1

# 2. Preview with real model calls but no writes (costs money!):
img-alt w/766.md --model deepseek-flash --no-write

# 3. Apply:
img-alt w/ --model deepseek-flash --lang zh-CN --concurrency 2
img-alt media/img/ --model deepseek-flash --lang zh-CN
```

The target decides the mode: a `.md` file or a directory containing `.md` runs the md
pipeline (in-place `![alt](url "title")` replacement, context taken automatically from
the text around each image); an image file or image directory runs the gallery pipeline
(XMP + jsonl). A mixed directory runs both.

Markdown files run in parallel: every image reference across every file shares one
`--concurrency` budget. Directory scans skip symlinks, so a Douyin archive laid out as
`notes/<id>/note.md + notes/by-title/*.md` is counted once; a symlinked file passed
explicitly on the command line is followed.

## What gets written

| `--xmp` | markdown | image bytes | sidecar |
|---|---|---|---|
| `auto` (default) / `always` | updated | XMP packet embedded | no |
| `never` | updated | untouched | `<stem>.img-alt.json` in gallery mode |

JSONL records carry `sha256_before`, `sha256_after`, and `xmp_written`, so a downstream
fix-up job can tell whether an original image file changed. In `--xmp=never` mode the
image hash never changes and the archive needs no repairs.

With mixed input (a directory containing both `.md` files and images) and an explicit
`--out-jsonl`, md records go to that path and gallery records go to
`<stem>-gallery.jsonl`, so the two schemas never mix.

## Limits, progress, resume

- `--max-files N` limits markdown files; `--max-images N` limits gallery images. `--limit`
  still exists as a deprecated alias that limits both.
- Progress lines report `files / images / calls / skipped / failed`; md mode prints every
  ~2 seconds (so one huge file still shows movement), gallery every 25 images.
- A rerun reads content hashes from the existing `--out-jsonl` for both modes. With
  `--xmp=never` this is the only resume cache, so a second run costs no VLM calls.
- `--mermaid-dir DIR` puts process-diagram `.mmd` files in one directory instead of beside
  each image; `--no-mermaid` disables them.
- `--budget-usd` stops new VLM calls once the estimated run cost reaches the cap;
  `--max-alt-chars N` truncates descriptions.
- Optional `~/.config/img-alt/config.toml` supplies defaults (CLI > config > environment).
  Keys: `model`, `lang`, `concurrency`, `xmp`, `max_files`, `max_images`, `price_in`,
  `price_out`, `mermaid_dir`, `no_mermaid`, `budget_usd`, `max_alt_chars`, `out_jsonl`,
  `base_url`, `api_key`, `force`, `empty_alt`, `timeout`, `temperature`.
- `--force` re-runs images even when the current alt is qualified, the XMP idempotency
  key matches, or the JSONL resume cache already has the content hash.
- `--empty-alt fill` (default) generates text for `![](img.png)` and for placeholder
  labels such as `![image](img.png)`; `--empty-alt skip` leaves both untouched.
- `--timeout SECONDS` (default 120) is the per-request HTTP timeout; `--temperature`
  (default 0.2) is passed to the model.
- A TTY run asks for confirmation before the first paid call; `--yes` skips the prompt.
  Pipes and CI are never blocked by the prompt.

## Run modes

- default: call the VLM, write md/images/jsonl.
- `--plan`: free local scan only — reference counts, unique-content counts after dedupe,
  decorative skip estimate, estimated VLM calls and cost. Never calls the model.
- `--no-write`: call the VLM but only produce `preview*.jsonl` + the first 3 diffs on
  the terminal; md/images are not touched.
- `--dry-run`: alias of `--no-write` (prints a reminder that it still calls the model
  and costs money).

## Robustness (v0.8.0)

- **Failure ledger**: every failure is appended to `failures.jsonl` / `failures-md.jsonl`
  with `path/image/error/at`; exit code is `1` when anything failed, `2` on usage errors.
- **Interruptible**: SIGINT/SIGTERM print `已处理 X/跳过 Y/失败 Z` style summary and exit 1
  without a traceback — rerun the same command to resume (jsonl/XMP resume is built in).
- **Content-hash dedupe**: identical image content is sent to the VLM once per run; every
  referencing path still gets its own XMP/jsonl entry. Reruns of processed batches cost 0 tokens.
- **Decorative local pre-check**: tiny (<16px) and near-solid small images are marked
  decorative in XMP locally — free on every later run.
- **Circuit breaker**: 20 consecutive client errors (401/400 class) stop the run with a
  clear message; progress is saved.
- **Atomic writes**: md, XMP (JPEG APP1 / PNG iTXt chunk with recomputed CRC / SVG
  `<metadata>` inside the root), and `.mmd` companions all go through temp + `os.replace`.
- **Image safety**: EXIF orientation applied before downsampling; encoded payload kept
  under 4MB (quality then geometry reduction) to avoid HTTP 413 permanent failures.
- **SVG idempotency**: hashes are computed with injected `title/desc/metadata` stripped,
  so reruns skip instead of reprocessing.
- **Concurrency**: default 2 (matches the long-run recommendation); markdown files and all
  their image references share one semaphore. Identical content is single-flighted per run.
- Bad images are isolated (`return_exceptions=True` + per-item try/except); one broken
  image never kills the batch.
- **Deterministic JSONL**: md records are committed in input-file order and reference
  order inside each file; gallery records follow input-image order. Files finish
  concurrently, but the log does not depend on completion order.
- **Encoding preservation**: md files are decoded and re-encoded as UTF-8 bytes; a BOM,
  CRLF line endings, and the trailing newline survive a rewrite. Images are never
  re-encoded just to add alt text.
- **Type-specific prompts**: the model receives focus text for photography, engineering,
  process diagrams, data charts, and math figures, and process diagrams can emit Mermaid.

## md-driver mode

Images are classified per reference:

- `../media/...` (local relative path): downsample/VLM pipeline; `![alt](url)` rewritten
  to `![alt](url "title")` in place.
- `http://shuxueji.com/...` (dead source-site link): alt replaced with the fixed string
  `原图下载失败`; no download, no VLM call.
- other external URLs: left untouched.

Parameters: `--context-chars` (default 400), `--concurrency` (default 2), `--limit N`,
`--out-jsonl`, `--price-in/--price-out` (USD per million tokens, adds a cost line).

Behaviour notes:
- Idempotent twice over: refs whose alt is already qualified (≥64 chars, or ≥20 CJK chars)
  or already `原图下载失败` are skipped; local media with a matching XMP idempotency key
  reuse the stored title/description without a VLM call. Rerun costs 0 tokens.
- Placeholder alts (`image`, `photo`, `screenshot`, repeated labels) are never considered
  qualified, so `--empty-alt fill` can replace them. `--empty-alt skip` leaves them alone.
  `--force` overrides qualified-alt, XMP, resume, and decorative-precheck skips.
- Prompt improvements do not change the XMP idempotency key, so existing descriptions are
  reused. Use `--force` when you want the new prompt applied to already-processed images.
- alt text is forced to a single line (real newlines flattened, whitespace collapsed);
  `]` and `"` are escaped.

## XMP containers (v0.7.0)

- JPEG: APP1 `http://ns.adobe.com/xap/1.0/` segment, length-correct replace/insert.
- PNG: uncompressed `iTXt` chunk (keyword `XML:com.adobe.xmp`), chunk-level rewrite with
  recomputed length + CRC; pre-existing XMP chunks are replaced, not clobbered.
- SVG: packet lives inside a `<metadata>` element **before `</svg>`** (valid XML);
  original SVG metadata is preserved. v0.6.x files with a packet appended after
  `</svg>` are repaired by removing the stray packet.
- Other formats: trailing xpacket (replace) or append.

## What's new in 0.8.0

- `--force` to reprocess; `--empty-alt fill|skip` for placeholder/empty alt text.
- `--timeout`, `--temperature`, and a TTY spend confirmation with `--yes`.
- `--version`, a real `pyproject.toml`, MIT `LICENSE`, and GitHub Actions CI.
- Deterministic JSONL order, BOM/CRLF/trailing-newline preservation, and type-specific
  prompt focus that is now actually sent to the model.
- Packaging cleanup: `tyro` removed; only `httpx` and `Pillow` remain.

The 0.7.x line already had XMP/sidecar output, JSONL resume, `--xmp=never`, provenance
hashes, `--max-files/--max-images`, `--mermaid-dir`, config files, and budget caps.

## Releasing

PyPI publishing uses GitHub Actions trusted publishing (OIDC); no API token is stored.

1. Bump `version` in `pyproject.toml` and `PACKAGE_VERSION` in `img_alt/core.py`.
2. Update `CHANGELOG.md`, commit, and push.
3. Create a GitHub release with tag `vX.Y.Z`.

The `publish.yml` workflow builds the sdist/wheel, runs `twine check`, and uploads to
PyPI through the `pypi` environment. The PyPI trusted publisher is scoped to
`mistfolio/img-alt`, workflow `publish.yml`, environment `pypi`.

## Local models (no cloud)

Any OpenAI-compatible `/chat/completions` endpoint works, including Ollama and LM Studio.

```bash
# Ollama (vision model)
ollama pull qwen2.5vl:7b
export IMGL_AT_BASE_URL=http://localhost:11434/v1
export IMGL_AT_API_KEY=ollama
img-alt w/ --model qwen2.5vl:7b --plan
img-alt w/ --model qwen2.5vl:7b --lang zh-CN --concurrency 1
```

LM Studio: start its local server, then use `IMGL_AT_BASE_URL=http://localhost:1234/v1`,
`IMGL_AT_API_KEY=lm-studio`, and the model id shown by `GET /v1/models`.

Localhost/127.0.0.1/::1 endpoints bypass system proxy settings automatically. For a LAN
hostname, add it to `NO_PROXY` so the request does not go through a corporate proxy.

Small local models sometimes return malformed JSON. The client retries, and the strict
parser rejects bad answers instead of writing them. Use `--no-write` first to inspect a
few results, and keep `--concurrency 1` on a single GPU.

## How it compares

`alt-text-llm` is the closest project on PyPI. Both generate alt text with a vision model;
the focus is different:

| | img-alt | alt-text-llm |
|---|---|---|
| Primary use | unattended batches and archives | interactive review |
| Inputs | Markdown, image directories | Markdown, HTML, wikilinks |
| Output | in-place md, XMP, sidecar JSON, JSONL | md/html alt text |
| Providers | any OpenAI-compatible endpoint | OpenRouter |
| Review | preview JSONL + diffs, no TUI | TUI label/apply flow |
| Resume/idempotency | content hash + XMP key + qualified alt | no XMP/content-hash resume |
| Cost control | `--plan`, `--budget-usd`, circuit breaker | no budget cap documented |

If you want a terminal review step for a handful of files, `alt-text-llm` is a good
choice. `img-alt` is built for the case where hundreds of files must be processed
without supervision and rerun safely.

Other packages worth a look: `alt-text` (EPUB/HTML, EbookFoundation), `image-captioning`,
`altify`, and `describe-image`. Most are smaller or narrower than the two above.

## Privacy and safety

- Images are sent to the endpoint you configure. The tool has no telemetry and no
  third-party service of its own.
- API keys come from `IMGL_AT_API_KEY` / `OPENAI_API_KEY` or the config file. A config
  file can contain a secret; keep it private and out of version control.
- `--xmp=never` keeps original image bytes unchanged. Descriptions then live in
  `<stem>.img-alt.json` sidecars and the JSONL log.
- A local endpoint (Ollama, LM Studio, vLLM) keeps images on your machine.
- Always run `--plan` first; it is free and reports the number of model calls.

## License

MIT. See `LICENSE`.

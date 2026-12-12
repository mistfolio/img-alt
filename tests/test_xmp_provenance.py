import asyncio
import hashlib
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from img_alt import cli
from img_alt.core import Stats, process_image, read_xmp_alt, sidecar_path
from tests.helpers import fake_vlm_answer, make_png, tempdir


def gallery_args(out, xmp="never") -> SimpleNamespace:
    return SimpleNamespace(context=None, no_write=False, out_jsonl=str(out), lang="zh-CN",
                           model="mock", xmp=xmp, context_dir=None, context_before=0,
                           context_after=0, mermaid_dir=None, no_mermaid=False,
                           budget_usd=None, price_in=None, price_out=None,
                           max_alt_chars=None, concurrency=2, force=False,
                           timeout=120, temperature=0.2, yes=False, plan=False)


class XmpNeverTests(unittest.TestCase):
    def test_never_leaves_bytes_untouched_and_writes_sidecar(self):
        with tempdir() as root:
            p = make_png(root / "001.png")
            before = p.read_bytes()
            stats = Stats()

            async def fake_call_vlm(*a, **kw):
                return fake_vlm_answer()

            async def go():
                with patch("img_alt.core.call_vlm", fake_call_vlm):
                    return await process_image(p, out_dir=p.parent, lang="zh-CN", model="mock",
                                               base_url="http://x", api_key="k", context="",
                                               stats=stats, client=object(), xmp_mode="never",
                                               write_sidecar=True)
            rec = asyncio.run(go())

            self.assertEqual(p.read_bytes(), before, "image bytes must not change")
            self.assertFalse(rec["xmp_written"])
            sha = hashlib.sha256(before).hexdigest()
            self.assertEqual(rec["sha256_before"], sha)
            self.assertEqual(rec["sha256_after"], sha)
            sc = sidecar_path(p)
            self.assertTrue(sc.exists())
            saved = json.loads(sc.read_text(encoding="utf-8"))
            self.assertEqual(saved["description"], rec["description"])
            self.assertEqual(saved["sha256_after"], sha)
            self.assertEqual(stats.calls, 1)

    def test_always_writes_xmp_and_changes_bytes(self):
        with tempdir() as root:
            p = make_png(root / "001.png")
            before = p.read_bytes()
            stats = Stats()

            async def fake_call_vlm(*a, **kw):
                return fake_vlm_answer()

            async def go():
                with patch("img_alt.core.call_vlm", fake_call_vlm):
                    return await process_image(p, out_dir=p.parent, lang="zh-CN", model="mock",
                                               base_url="http://x", api_key="k", context="",
                                               stats=stats, client=object(), xmp_mode="auto")
            rec = asyncio.run(go())

            self.assertNotEqual(p.read_bytes(), before)
            self.assertTrue(rec["xmp_written"])
            self.assertNotEqual(rec["sha256_before"], rec["sha256_after"])
            _, desc, _, title = read_xmp_alt(p.read_bytes())
            self.assertEqual(desc, rec["description"])
            self.assertEqual(title, rec["title"])
            self.assertFalse(sidecar_path(p).exists())

    def test_never_reuses_existing_xmp_without_a_call(self):
        with tempdir() as root:
            p = make_png(root / "001.png")
            calls = {"n": 0}

            async def fake_call_vlm(*a, **kw):
                calls["n"] += 1
                return fake_vlm_answer()

            async def go():
                with patch("img_alt.core.call_vlm", fake_call_vlm):
                    await process_image(p, out_dir=p.parent, lang="zh-CN", model="mock",
                                        base_url="http://x", api_key="k", context="",
                                        stats=Stats(), client=object(), xmp_mode="always")
                    calls["n"] = 0
                    rec = await process_image(p, out_dir=p.parent, lang="zh-CN", model="mock",
                                              base_url="http://x", api_key="k", context="",
                                              stats=Stats(), client=object(), xmp_mode="never",
                                              write_sidecar=True)
                    return rec
            rec = asyncio.run(go())
            self.assertEqual(calls["n"], 0, "an existing matching XMP packet is free to reuse")
            self.assertTrue(rec["description"])
            self.assertFalse(rec["xmp_written"])
            self.assertTrue(sidecar_path(p).exists())


class GalleryNeverTests(unittest.TestCase):
    def test_gallery_writes_jsonl_and_sidecars_without_touching_images(self):
        with tempdir() as root:
            imgs = [make_png(root / "img" / f"{i}.png") for i in range(2)]
            before = {p: p.read_bytes() for p in imgs}
            out = root / "alt-texts.jsonl"
            calls = {"n": 0}

            async def fake_call_vlm(*a, **kw):
                calls["n"] += 1
                return fake_vlm_answer()

            with patch("img_alt.core.call_vlm", fake_call_vlm):
                rc = cli.run_gallery(imgs, gallery_args(out), "http://fake", "k", [root])
            self.assertEqual(rc, 0)
            self.assertEqual(calls["n"], 2)
            lines = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
            self.assertEqual(len(lines), 2)
            for rec in lines:
                self.assertFalse(rec["xmp_written"])
                self.assertEqual(rec["sha256_before"], rec["sha256_after"])
            for p in imgs:
                self.assertEqual(p.read_bytes(), before[p])
                self.assertTrue(sidecar_path(p).exists())

            # second run: out-jsonl hashes make it free
            with patch("img_alt.core.call_vlm", fake_call_vlm):
                rc = cli.run_gallery(imgs, gallery_args(out), "http://fake", "k", [root])
            self.assertEqual(rc, 0)
            self.assertEqual(calls["n"], 2, "rerun must not call the VLM again")
            self.assertEqual(len([l for l in out.read_text().splitlines() if l.strip()]), 2)

    def test_duplicate_content_writes_metadata_for_every_path(self):
        with tempdir() as root:
            a = make_png(root / "img" / "a.png")
            b = root / "img" / "b.png"
            b.write_bytes(a.read_bytes())
            out = root / "alt-texts.jsonl"
            calls = {"n": 0}

            async def fake_call_vlm(*args, **kw):
                calls["n"] += 1
                return fake_vlm_answer()

            with patch("img_alt.core.call_vlm", fake_call_vlm):
                rc = cli.run_gallery([a, b], gallery_args(out, xmp="always"),
                                     "http://fake", "k", [root])
            self.assertEqual(rc, 0)
            self.assertEqual(calls["n"], 1, "identical content is sent once")
            lines = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
            self.assertEqual(len(lines), 1, "jsonl stays one line per unique content")
            for p in (a, b):
                key, desc, _, title = read_xmp_alt(p.read_bytes())
                self.assertTrue(key and desc and title, f"{p.name} must carry its own XMP")


class MarkdownNeverTests(unittest.TestCase):
    def test_md_mode_never_rewrites_markdown_but_not_images(self):
        with tempdir() as root:
            img = make_png(root / "img" / "001.png")
            md = root / "note.md"
            md.write_text("![old](img/001.png)\n", encoding="utf-8")
            before = img.read_bytes()
            out = root / "records.jsonl"
            args = SimpleNamespace(context=None, model="mock", lang="zh-CN", no_write=False,
                                   out_jsonl=str(out), concurrency=2, context_chars=80,
                                   xmp="never", mermaid_dir=None, no_mermaid=False,
                                   budget_usd=None, price_in=None, price_out=None,
                                   max_alt_chars=None, force=False, empty_alt="fill",
                                   timeout=120, temperature=0.2, yes=False, plan=False)

            async def fake_call_vlm(*a, **kw):
                return fake_vlm_answer()

            with patch("img_alt.core.call_vlm", fake_call_vlm):
                self.assertEqual(cli.run_md([md], args, "http://fake", "k", [root]), 0)
            self.assertIn('"标题"', md.read_text(encoding="utf-8"))
            self.assertEqual(img.read_bytes(), before, "md mode + --xmp=never leaves the image alone")
            self.assertFalse(sidecar_path(img).exists(), "sidecars are a gallery-mode affordance")
            rec = json.loads(out.read_text().strip())
            self.assertFalse(rec["xmp_written"])
            self.assertEqual(rec["sha256_before"], rec["sha256_after"])


class MermaidTests(unittest.TestCase):
    def test_mermaid_dir_and_disable(self):
        with tempdir() as root:
            img = make_png(root / "img" / "001.png")
            mmd_dir = root / "diagrams"

            async def fake_call_vlm(*a, **kw):
                ans = fake_vlm_answer(itype="process")
                ans["obj"]["mermaid"] = "graph TD; A-->B"
                return ans

            async def go(mermaid_dir, enabled):
                with patch("img_alt.core.call_vlm", fake_call_vlm):
                    return await process_image(img, out_dir=img.parent, lang="zh-CN",
                                               model="mock", base_url="x", api_key="k",
                                               context="", stats=Stats(), client=object(),
                                               xmp_mode="never", mermaid_dir=mermaid_dir,
                                               write_mermaid_files=enabled)

            asyncio.run(go(mmd_dir, True))
            self.assertTrue((mmd_dir / "001.mmd").exists())
            self.assertFalse((img.parent / "001.mmd").exists())

            (mmd_dir / "001.mmd").unlink()
            asyncio.run(go(mmd_dir, False))
            self.assertFalse((mmd_dir / "001.mmd").exists())


class BudgetAndCapTests(unittest.TestCase):
    def test_budget_stops_before_the_first_call(self):
        with tempdir() as root:
            p = make_png(root / "001.png")
            stats = Stats()

            async def fake_call_vlm(*a, **kw):
                raise AssertionError("must not be called")

            async def go():
                with patch("img_alt.core.call_vlm", fake_call_vlm):
                    return await process_image(p, out_dir=p.parent, lang="zh-CN", model="m",
                                               base_url="x", api_key="k", context="", stats=stats,
                                               client=object(), xmp_mode="never",
                                               budget_usd=0.0, price_in=1.0, price_out=1.0)
            self.assertIsNone(asyncio.run(go()))
            self.assertTrue(stats.budget_hit)
            self.assertEqual(stats.calls, 0)

    def test_max_alt_chars_caps_the_description(self):
        with tempdir() as root:
            p = make_png(root / "001.png")
            long_answer = fake_vlm_answer(description="a" * 200)

            async def fake_call_vlm(*a, **kw):
                return long_answer

            async def go():
                with patch("img_alt.core.call_vlm", fake_call_vlm):
                    return await process_image(p, out_dir=p.parent, lang="en-US", model="m",
                                               base_url="x", api_key="k", context="",
                                               stats=Stats(), client=object(), xmp_mode="never",
                                               max_alt_chars=50)
            rec = asyncio.run(go())
            self.assertEqual(len(rec["description"]), 50)


if __name__ == "__main__":
    unittest.main()

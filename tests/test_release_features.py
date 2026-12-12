import asyncio
import hashlib
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from img_alt import cli, core, mdcli
from img_alt.core import Stats, content_hash_bytes, process_image
from tests.helpers import fake_vlm_answer, make_png, tempdir


def md_args(out, **over):
    base = dict(context=None, model="mock", lang="zh-CN", no_write=False, out_jsonl=str(out),
                concurrency=3, context_chars=80, xmp="never", mermaid_dir=None,
                no_mermaid=False, budget_usd=None, price_in=None, price_out=None,
                max_alt_chars=None, force=False, empty_alt="fill", timeout=120,
                temperature=0.2, yes=False, plan=False)
    base.update(over)
    return SimpleNamespace(**base)


def gallery_args(out, **over):
    base = dict(context=None, no_write=False, out_jsonl=str(out), lang="zh-CN",
                model="mock", xmp="never", context_dir=None, context_before=0,
                context_after=0, mermaid_dir=None, no_mermaid=False, budget_usd=None,
                price_in=None, price_out=None, max_alt_chars=None, concurrency=3,
                force=False, timeout=120, temperature=0.2, yes=False, plan=False)
    base.update(over)
    return SimpleNamespace(**base)


def fake_process_image(calls, description="描述" * 40, delays=None):
    async def fake(p, **kw):
        calls.append(str(p))
        if delays is not None:
            await asyncio.sleep(delays(p))
        raw = p.read_bytes()
        return {"path": str(p), "hash": content_hash_bytes(raw, p.suffix),
                "type": "photography", "title": "标题", "description": description,
                "lang": "zh-CN", "model": "mock", "tokens": {"in": 1, "out": 1},
                "sha256_before": hashlib.sha256(raw).hexdigest(),
                "sha256_after": hashlib.sha256(raw).hexdigest(), "xmp_written": False}
    return fake


class ForceTests(unittest.TestCase):
    def test_md_force_reprocesses_a_qualified_alt(self):
        with tempdir() as root:
            make_png(root / "img" / "001.png")
            md = root / "note.md"
            md.write_text(f"![{'描述' * 40}](img/001.png)\n", encoding="utf-8")
            out = root / "records.jsonl"
            calls = []
            fake = fake_process_image(calls, description="新的描述" * 20)

            with patch("img_alt.mdcli.process_image", fake):
                self.assertEqual(cli.run_md([md], md_args(out), "http://fake", "k", [root]), 0)
            self.assertEqual(calls, [], "a qualified alt is skipped by default")

            with patch("img_alt.mdcli.process_image", fake):
                self.assertEqual(cli.run_md([md], md_args(out, force=True),
                                            "http://fake", "k", [root]), 0)
            self.assertEqual(len(calls), 1)
            self.assertIn("新的描述", md.read_text(encoding="utf-8"))

    def test_gallery_force_ignores_the_resume_cache(self):
        with tempdir() as root:
            imgs = [make_png(root / "img" / f"{i}.png") for i in range(2)]
            out = root / "alt.jsonl"
            calls = {"n": 0}

            async def fake_call_vlm(*a, **kw):
                calls["n"] += 1
                return fake_vlm_answer()

            with patch("img_alt.core.call_vlm", fake_call_vlm):
                self.assertEqual(cli.run_gallery(imgs, gallery_args(out), "http://fake", "k", [root]), 0)
                self.assertEqual(calls["n"], 2)
                self.assertEqual(cli.run_gallery(imgs, gallery_args(out), "http://fake", "k", [root]), 0)
                self.assertEqual(calls["n"], 2, "resume skips the second run")
                self.assertEqual(cli.run_gallery(imgs, gallery_args(out, force=True),
                                                 "http://fake", "k", [root]), 0)
            self.assertEqual(calls["n"], 4, "force re-runs both images")

    def test_core_force_bypasses_the_xmp_idempotency_key(self):
        with tempdir() as root:
            p = make_png(root / "001.png")
            calls = {"n": 0}

            async def fake_call_vlm(*a, **kw):
                calls["n"] += 1
                return fake_vlm_answer()

            async def run(force):
                with patch("img_alt.core.call_vlm", fake_call_vlm):
                    return await process_image(p, out_dir=p.parent, lang="zh-CN", model="m",
                                               base_url="x", api_key="k", context="",
                                               stats=Stats(), client=object(), xmp_mode="always",
                                               force=force)

            asyncio.run(run(False))
            self.assertEqual(calls["n"], 1)
            self.assertIsNone(asyncio.run(run(False)), "matching XMP is skipped")
            self.assertEqual(calls["n"], 1)
            self.assertIsNotNone(asyncio.run(run(True)))
            self.assertEqual(calls["n"], 2)


class EmptyAltTests(unittest.TestCase):
    def test_placeholders_are_never_qualified(self):
        self.assertFalse(mdcli.is_qualified_alt(""))
        self.assertFalse(mdcli.is_qualified_alt("screenshot"))
        self.assertFalse(mdcli.is_qualified_alt("  SCREENSHOT  "))
        self.assertFalse(mdcli.is_qualified_alt("图片"))
        self.assertFalse(mdcli.is_qualified_alt("TODO"))
        self.assertFalse(mdcli.is_qualified_alt(" ".join(["image"] * 20)))
        self.assertTrue(mdcli.is_qualified_alt(
            "A detailed description of the dashboard and all of the controls visible on it"))

    def test_placeholder_skip_leaves_the_label_alone(self):
        with tempdir() as root:
            make_png(root / "img" / "001.png")
            md = root / "note.md"
            md.write_text("![image](img/001.png)\n", encoding="utf-8")
            calls = []
            with patch("img_alt.mdcli.process_image", fake_process_image(calls)):
                cli.run_md([md], md_args(root / "skip.jsonl", empty_alt="skip"),
                           "http://fake", "k", [root])
            self.assertEqual(calls, [])
            self.assertEqual(md.read_text(encoding="utf-8"), "![image](img/001.png)\n")

    def test_empty_alt_fill_vs_skip(self):
        with tempdir() as root:
            make_png(root / "img" / "001.png")
            md = root / "note.md"
            calls = []
            fake = fake_process_image(calls)

            md.write_text("![](img/001.png)\n", encoding="utf-8")
            with patch("img_alt.mdcli.process_image", fake):
                cli.run_md([md], md_args(root / "skip.jsonl", empty_alt="skip"),
                           "http://fake", "k", [root])
            self.assertEqual(calls, [], "empty alt is decorative when asked to skip")
            self.assertEqual(md.read_text(encoding="utf-8"), "![](img/001.png)\n")

            with patch("img_alt.mdcli.process_image", fake):
                cli.run_md([md], md_args(root / "fill.jsonl", empty_alt="fill"),
                           "http://fake", "k", [root])
            self.assertEqual(len(calls), 1)
            self.assertIn("标题", md.read_text(encoding="utf-8"))


class EncodingTests(unittest.TestCase):
    def test_crlf_bom_and_trailing_newline_are_preserved(self):
        with tempdir() as root:
            make_png(root / "img" / "001.png")
            md = root / "note.md"
            original = b"\xef\xbb\xbf# t\r\n\r\n![old](img/001.png)\r\n"
            md.write_bytes(original)
            calls = []
            with patch("img_alt.mdcli.process_image", fake_process_image(calls)):
                cli.run_md([md], md_args(root / "records.jsonl"), "http://fake", "k", [root])
            data = md.read_bytes()
            self.assertTrue(data.startswith(b"\xef\xbb\xbf"), "BOM preserved")
            self.assertTrue(data.endswith(b"\r\n"), "trailing CRLF preserved")
            self.assertEqual(data.count(b"\n"), data.count(b"\r\n"), "no bare LF introduced")
            self.assertNotIn(b"\r\r\n", data)
            self.assertIn("标题".encode(), data)


class JsonlOrderTests(unittest.TestCase):
    def test_records_are_committed_in_file_and_reference_order(self):
        with tempdir() as root:
            mds = []
            for i in range(3):
                refs = []
                for j in range(2):
                    make_png(root / "img" / f"{i}_{j}.png")
                    refs.append(f"![old](img/{i}_{j}.png)")
                md = root / f"{i}.md"
                md.write_text("\n\n".join(refs) + "\n", encoding="utf-8")
                mds.append(md)
            out = root / "records.jsonl"

            # Make file 0 finish last so completion order differs from input order.
            def delays(p):
                return 0.05 if "0_0" in p.name else 0.0

            calls = []
            with patch("img_alt.mdcli.process_image", fake_process_image(calls, delays=delays)):
                cli.run_md(mds, md_args(out, concurrency=3), "http://fake", "k", [root])

            records = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
            self.assertEqual(len(records), 6)
            expected_paths = [str(m) for m in mds for _ in range(2)]
            self.assertEqual([r["path"] for r in records], expected_paths)
            self.assertEqual([r["image"] for r in records],
                             [f"img/{i}_{j}.png" for i in range(3) for j in range(2)])

    def test_gallery_records_follow_input_order(self):
        with tempdir() as root:
            imgs = [make_png(root / "img" / f"{i}.png") for i in range(3)]
            out = root / "alt.jsonl"

            def delays(p):
                return 0.05 if p.name == "0.png" else 0.0

            calls = []
            with patch("img_alt.cli.process_image", fake_process_image(calls, delays=delays)):
                cli.run_gallery(imgs, gallery_args(out, concurrency=3), "http://fake", "k", [root])
            records = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
            self.assertEqual([r["path"] for r in records], [str(p) for p in imgs])


class SpendConfirmationTests(unittest.TestCase):
    class TTY:
        def isatty(self):
            return True

    def args(self, **over):
        base = dict(yes=False, plan=False, concurrency=2)
        base.update(over)
        return SimpleNamespace(**base)

    def test_no_answer_aborts(self):
        with patch.object(sys, "stdin", self.TTY()), patch.object(sys, "stdout", self.TTY()), \
                patch("builtins.input", return_value="n"), redirect_stderr(io.StringIO()):
            self.assertFalse(cli.confirm_spend(self.args(), 1, 2))

    def test_yes_answer_proceeds(self):
        with patch.object(sys, "stdin", self.TTY()), patch.object(sys, "stdout", self.TTY()), \
                patch("builtins.input", return_value="yes"), redirect_stderr(io.StringIO()):
            self.assertTrue(cli.confirm_spend(self.args(), 1, 2))

    def test_flag_and_non_tty_skip_the_prompt(self):
        self.assertTrue(cli.confirm_spend(self.args(yes=True), 1, 2))
        with patch.object(sys, "stdin", io.StringIO()), patch.object(sys, "stdout", io.StringIO()):
            self.assertTrue(cli.confirm_spend(self.args(), 1, 2))

    def test_eof_aborts(self):
        with patch.object(sys, "stdin", self.TTY()), patch.object(sys, "stdout", self.TTY()), \
                patch("builtins.input", side_effect=EOFError), redirect_stderr(io.StringIO()):
            self.assertFalse(cli.confirm_spend(self.args(), 1, 2))


class LocalClientTests(unittest.TestCase):
    def test_local_endpoints_ignore_system_proxy_settings(self):
        for url in ("http://localhost:11434/v1", "http://127.0.0.1:1234/v1",
                    "http://[::1]:8000/v1"):
            c = core.make_http_client(url, 5)
            self.assertFalse(c.trust_env, url)
            asyncio.run(c.aclose())
        c = core.make_http_client("https://api.example.com/v1", 5)
        self.assertTrue(c.trust_env)
        asyncio.run(c.aclose())


class ReleaseMetadataTests(unittest.TestCase):
    def test_version_flag(self):
        out = io.StringIO()
        with self.assertRaises(SystemExit) as cm, redirect_stdout(out):
            cli.main(["--version"])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn(core.PACKAGE_VERSION, out.getvalue())

    def test_system_prompt_includes_type_focus(self):
        for name in ("photography", "engineering", "process", "data", "math"):
            self.assertIn(f"{name}:", core.SYSTEM_PROMPT)
        self.assertIn("Follow the type-specific focus", core.SYSTEM_PROMPT)

    def test_mixed_input_splits_the_explicit_jsonl(self):
        seen = {}

        def fake_md(mds, args, *rest):
            seen["md"] = args.out_jsonl
            return 0

        def fake_gallery(imgs, args, *rest):
            seen["gallery"] = args.out_jsonl
            return 0

        with tempdir() as root:
            md = root / "note.md"
            md.write_text("x", encoding="utf-8")
            img = make_png(root / "a.png")
            out = root / "out.jsonl"
            with patch.object(cli, "load_config", return_value={}), \
                    patch.object(cli, "collect_md", return_value=[md]), \
                    patch.object(cli, "collect_images", return_value=[img]), \
                    patch.object(cli, "confirm_spend", return_value=True), \
                    patch.object(cli, "run_md", fake_md), \
                    patch.object(cli, "run_gallery", fake_gallery), \
                    patch.dict(os.environ, {"IMGL_AT_BASE_URL": "x", "IMGL_AT_API_KEY": "k"}):
                with self.assertRaises(SystemExit) as cm:
                    cli.main([str(root), "--model", "m", "--out-jsonl", str(out)])
            self.assertEqual(cm.exception.code, 0)
            self.assertEqual(seen["md"], str(out))
            self.assertEqual(str(seen["gallery"]), str(root / "out-gallery.jsonl"))


if __name__ == "__main__":
    unittest.main()

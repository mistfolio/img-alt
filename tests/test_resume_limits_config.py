import hashlib
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from img_alt import cli
from img_alt.core import content_hash_bytes
from tests.helpers import make_png, tempdir


class ResumeFromJsonlTests(unittest.TestCase):
    def test_second_md_run_reuses_jsonl_hashes(self):
        with tempdir() as root:
            make_png(root / "img" / "001.png")
            md = root / "note.md"
            md.write_text("![old](img/001.png)\n", encoding="utf-8")
            out = root / "records.jsonl"
            args = SimpleNamespace(context=None, model="mock", lang="zh-CN", no_write=False,
                                   out_jsonl=str(out), concurrency=1, context_chars=80,
                                   xmp="never", mermaid_dir=None, no_mermaid=False,
                                   budget_usd=None, price_in=None, price_out=None,
                                   max_alt_chars=None, force=False, empty_alt="fill",
                                   timeout=120, temperature=0.2, yes=False, plan=False)
            calls = {"n": 0}

            async def fake_process_image(p, **kw):
                calls["n"] += 1
                h = content_hash_bytes(p.read_bytes(), p.suffix)
                return {"path": str(p), "hash": h, "type": "photography", "title": "标题",
                        "description": "描述" * 40, "lang": "zh-CN", "model": "mock",
                        "tokens": {"in": 1, "out": 1},
                        "sha256_before": hashlib.sha256(p.read_bytes()).hexdigest(),
                        "sha256_after": hashlib.sha256(p.read_bytes()).hexdigest(),
                        "xmp_written": False}

            with patch("img_alt.mdcli.process_image", fake_process_image):
                self.assertEqual(cli.run_md([md], args, "http://fake", "k", [root]), 0)
            self.assertEqual(calls["n"], 1)
            self.assertIn('"标题"', md.read_text(encoding="utf-8"))

            md.write_text("![old](img/001.png)\n", encoding="utf-8")
            with patch("img_alt.mdcli.process_image", fake_process_image):
                self.assertEqual(cli.run_md([md], args, "http://fake", "k", [root]), 0)
            self.assertEqual(calls["n"], 1, "resume must avoid a second paid call")
            self.assertIn('"标题"', md.read_text(encoding="utf-8"))

            lines = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[1]["kind"], "resume")
            self.assertFalse(lines[1]["xmp_written"])


class LimitTests(unittest.TestCase):
    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            cli.main(argv)
        return out.getvalue(), err.getvalue()

    def test_max_files_and_max_images_are_independent(self):
        with tempdir() as root:
            mdroot = root / "docs"
            mdroot.mkdir()
            for i in range(3):
                (mdroot / f"{i}.md").write_text(f"# {i}\n", encoding="utf-8")
            imgroot = root / "imgs"
            imgroot.mkdir()
            for i in range(3):
                make_png(imgroot / f"{i}.png")

            out, _ = self.run_main([str(mdroot), "--model", "m", "--plan", "--max-files", "2"])
            self.assertIn("md: files=2", out)

            out, _ = self.run_main([str(imgroot), "--model", "m", "--plan", "--max-images", "2"])
            self.assertIn("gallery: images=2", out)

    def test_limit_is_a_deprecated_alias_for_both(self):
        with tempdir() as root:
            for i in range(3):
                (root / f"{i}.md").write_text(f"# {i}\n", encoding="utf-8")
                make_png(root / f"{i}.png")
            out, err = self.run_main([str(root), "--model", "m", "--plan", "--limit", "1"])
            self.assertIn("md: files=1", out)
            self.assertIn("gallery: images=1", out)
            self.assertIn("deprecated", err)


class ConfigTests(unittest.TestCase):
    def test_load_config_maps_keys_and_warns_unknown(self):
        with tempdir() as root:
            cfg = root / "config.toml"
            cfg.write_text('model = "m"\nconcurrency = 7\nxmp = "never"\n'
                           'mermaid-dir = "out/mmd"\nbogus = 1\n', encoding="utf-8")
            err = io.StringIO()
            with redirect_stderr(err):
                loaded = cli.load_config(str(cfg))
            self.assertEqual(loaded["model"], "m")
            self.assertEqual(loaded["concurrency"], 7)
            self.assertEqual(loaded["mermaid_dir"], "out/mmd")
            self.assertNotIn("bogus", loaded)
            self.assertIn("bogus", err.getvalue())

    def test_config_can_supply_the_model(self):
        with tempdir() as root:
            (root / "note.md").write_text("# hi\n", encoding="utf-8")
            cfg = root / "config.toml"
            cfg.write_text('model = "from-config"\n', encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                cli.main([str(root / "note.md"), "--config", str(cfg), "--plan"])
            self.assertIn("md: files=1", out.getvalue())


if __name__ == "__main__":
    unittest.main()

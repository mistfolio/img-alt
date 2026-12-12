import asyncio
import hashlib
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from img_alt import cli
from tests.helpers import make_png, tempdir


def md_args(out: Path, concurrency: int = 4) -> SimpleNamespace:
    return SimpleNamespace(context=None, model="mock", lang="zh-CN", no_write=False,
                           out_jsonl=str(out), concurrency=concurrency, context_chars=80,
                           xmp="never", mermaid_dir=None, no_mermaid=False, budget_usd=None,
                           price_in=None, price_out=None, max_alt_chars=None,
                           force=False, empty_alt="fill", timeout=120, temperature=0.2,
                           yes=False, plan=False)


class CrossFileConcurrencyTests(unittest.TestCase):
    def test_files_run_in_parallel_under_one_semaphore(self):
        with tempdir() as root:
            mds = []
            for i in range(6):
                refs = []
                for j in range(3):
                    img = make_png(root / "img" / f"{i}_{j}.png")
                    refs.append(f"![old]({img.relative_to(root).as_posix()})")
                md = root / f"{i}.md"
                md.write_text("\n\n".join(refs) + "\n", encoding="utf-8")
                mds.append(md)

            state = {"cur": 0, "max": 0, "calls": 0}

            async def fake_process_image(p, **kw):
                state["cur"] += 1
                state["max"] = max(state["max"], state["cur"])
                state["calls"] += 1
                await asyncio.sleep(0.05)
                state["cur"] -= 1
                return {"path": str(p), "hash": hashlib.sha256(p.read_bytes()).hexdigest(),
                        "type": "photography", "title": "标题", "description": "描述" * 40,
                        "lang": "zh-CN", "model": "mock", "tokens": {"in": 1, "out": 1},
                        "sha256_before": hashlib.sha256(p.read_bytes()).hexdigest(),
                        "sha256_after": hashlib.sha256(p.read_bytes()).hexdigest(),
                        "xmp_written": False}

            out = root / "records.jsonl"
            with patch("img_alt.mdcli.process_image", fake_process_image):
                rc = cli.run_md(mds, md_args(out, concurrency=4), "http://fake", "key", [root])

            self.assertEqual(rc, 0)
            self.assertEqual(state["calls"], 18)
            self.assertGreaterEqual(state["max"], 2, "files should overlap")
            self.assertLessEqual(state["max"], 4, "shared semaphore must cap concurrency")

            lines = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
            self.assertEqual(len(lines), 18, "one record per reference, no interleaved/corrupt lines")
            self.assertEqual(len({(r["path"], r["image"]) for r in lines}), 18)
            for r in lines:
                for key in ("sha256_before", "sha256_after", "xmp_written"):
                    self.assertIn(key, r)
                self.assertFalse(r["xmp_written"])
            for md in mds:
                self.assertIn('"标题"', md.read_text(encoding="utf-8"))

    def test_identical_content_calls_vlm_once_across_files(self):
        with tempdir() as root:
            img = make_png(root / "img" / "same.png")
            rel = img.relative_to(root).as_posix()
            mds = []
            for i in range(2):
                md = root / f"{i}.md"
                md.write_text(f"![old]({rel})\n", encoding="utf-8")
                mds.append(md)

            calls = {"n": 0}

            async def fake_process_image(p, **kw):
                calls["n"] += 1
                await asyncio.sleep(0.05)
                return {"path": str(p), "hash": hashlib.sha256(p.read_bytes()).hexdigest(),
                        "type": "photography", "title": "标题", "description": "描述" * 40,
                        "lang": "zh-CN", "model": "mock", "tokens": {"in": 1, "out": 1}}

            out = root / "records.jsonl"
            with patch("img_alt.mdcli.process_image", fake_process_image):
                rc = cli.run_md(mds, md_args(out, concurrency=2), "http://fake", "key", [root])

            self.assertEqual(rc, 0)
            self.assertEqual(calls["n"], 1, "same content must not be sent to the VLM twice")
            for md in mds:
                self.assertIn('"标题"', md.read_text(encoding="utf-8"))
            lines = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
            self.assertEqual(len(lines), 2)
            self.assertEqual({r["kind"] for r in lines}, {"vlm", "dedupe"})


if __name__ == "__main__":
    unittest.main()

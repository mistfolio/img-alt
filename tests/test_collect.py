import os
import unittest

from img_alt import cli
from img_alt.core import collect_images
from tests.helpers import make_png, tempdir


class CollectMarkdownTests(unittest.TestCase):
    def test_directory_scan_skips_symlinks_and_dedupes(self):
        with tempdir() as root:
            (root / "a").mkdir()
            (root / "b").mkdir()
            (root / "a" / "note.md").write_text("# a\n", encoding="utf-8")
            (root / "b" / "note.md").write_text("# b\n", encoding="utf-8")
            (root / "README.md").write_text("docs\n", encoding="utf-8")
            (root / "by-title").mkdir()
            os.symlink(root / "a" / "note.md", root / "by-title" / "a title.md")
            os.symlink(root / "a", root / "linked-dir")

            mds = cli.dedupe_paths(cli.collect_md(root))
            rel = sorted(str(p.relative_to(root)) for p in mds)
            self.assertEqual(rel, ["README.md", "a/note.md", "b/note.md"])

    def test_explicit_symlink_file_is_dereferenced(self):
        with tempdir() as root:
            (root / "real").mkdir()
            real = root / "real" / "note.md"
            real.write_text("# real\n", encoding="utf-8")
            link = root / "alias.md"
            os.symlink(real, link)
            self.assertEqual(cli.collect_md(link), [real.resolve()])

    def test_same_file_reached_twice_counts_once(self):
        with tempdir() as root:
            real = root / "note.md"
            real.write_text("# n\n", encoding="utf-8")
            link = root / "alias.md"
            os.symlink(real, link)
            self.assertEqual(len(cli.dedupe_paths([real, link])), 1)


class CollectImageTests(unittest.TestCase):
    def test_directory_scan_skips_symlinks(self):
        with tempdir() as root:
            real = make_png(root / "img" / "001.png")
            os.symlink(real, root / "img" / "001-title.png")
            os.symlink(root / "img", root / "linked-images")
            self.assertEqual(collect_images(root), [real])

    def test_explicit_symlink_is_dereferenced(self):
        with tempdir() as root:
            real = make_png(root / "img" / "001.png")
            link = root / "link.png"
            os.symlink(real, link)
            self.assertEqual(collect_images(link), [real.resolve()])


if __name__ == "__main__":
    unittest.main()

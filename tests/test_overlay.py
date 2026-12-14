"""CPU-only regressions: no engine, PyTorch, device or build needed."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

from scripts.gen_tree7_table import EXPECTED, table
from scripts.make_overlay import PATCHES, ROOT, apply_diff


class ExactPatchTest(unittest.TestCase):
    header = "--- a/vllm/example.py\n+++ b/vllm/example.py\n"
    patch = "@@ -2,2 +2,2 @@\n b\n-c\n+d\n"

    def apply(self, source, body):
        return apply_diff(source, self.header + body, "example.py")

    def test_context_and_removal_must_match_at_exact_offset(self):
        self.assertEqual(self.apply("a\nb\nc\n", self.patch), "a\nb\nd\n")
        for source in ("a\nx\nc\n", "a\nb\nx\n", "extra\na\nb\nc\n"):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "context"):
                self.apply(source, self.patch)

    def test_reject_bad_lengths_and_coordinates(self):
        for body in ("", self.patch[:-3], self.patch.replace("+2,2", "+3,2"),
                     self.patch.replace("-2,2", "-2,3")):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.apply("a\nb\nc\n", body)

    def test_multiple_hunks_no_final_newline(self):
        body = ("@@ -0,0 +1 @@\n+first\n@@ -2 +3 @@\n-b\n"
                "\\ No newline at end of file\n+c\n\\ No newline at end of file\n")
        self.assertEqual(self.apply("a\nb", body), "first\na\nc")

    def test_manifest(self):
        entries = json.loads((PATCHES / "manifest.json").read_text())["patches"]
        self.assertEqual(len(entries), 17)
        self.assertEqual(len({e["module"] for e in entries}), 17)
        self.assertEqual({e["patch"] for e in entries}, {p.name for p in PATCHES.glob("*.patch")})
        for entry in entries:
            rel = "vllm/" + entry["rel"]
            self.assertEqual(rel, entry["module"].replace(".", "/") + ".py")
            lines = (PATCHES / entry["patch"]).read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[:2], ["--- a/" + rel, "+++ b/" + rel])

    def test_replaced_modules_keep_post_import_hooks(self):
        # Load only the finder, not torch or vLLM. The manifest is enough to
        # resolve replacement paths before the overlay has been generated.
        code = """
import os, runpy, sys
from pathlib import Path
root = Path.cwd()
sys.path.insert(0, str(root / 'python/v1002x2'))
os.environ.update(AR2X2_ENABLE='1', V1002X2_OVERLAY_DIR=str(root / 'patches'))
site = runpy.run_path(str(root / 'python/v1002x2/overlay_sitecustomize.py'), run_name='sitecustomize')
finder = sys.meta_path[0]
hooks = site['_HOOKS']
assert len(hooks) == 9 and len(finder.sources) == 17
assert hooks.keys() & finder.sources.keys() == {
    'vllm.v1.worker.gpu.model_runner',
    'vllm.v1.worker.gpu.spec_decode.dflash2.speculator',
    'vllm.models.qwen4_exp.nvidia.ops.qsa',
    'vllm.models.qwen4_exp.nvidia.hyperconnection',
    'vllm.models.qwen4_exp.nvidia.model',
}
for name, path in finder.sources.items():
    spec = finder.find_spec(name)
    assert Path(spec.origin) == path
    assert isinstance(spec.loader, site['_PostImportLoader']) == (name in hooks)
assert site['_parse_cpus']('0-2,8,10-11') == {0,1,2,8,10,11}
"""
        subprocess.run([sys.executable, "-IB", "-c", code], cwd=ROOT, check=True)

    def test_no_in_place_overlay(self):
        proc = subprocess.run([sys.executable, "-IB", str(ROOT / "scripts/make_overlay.py"),
                               "--vllm-dir", str(ROOT), "--output", str(ROOT), "--check"],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("disjoint", proc.stderr)

    def test_tree7_layout(self):
        plans = table()
        self.assertEqual(plans.shape, (5040, 8, 4, 4))
        self.assertEqual(plans.nbytes, 645120)
        self.assertEqual(hashlib.sha256(plans.tobytes()).hexdigest(), EXPECTED)


if __name__ == "__main__":
    unittest.main()

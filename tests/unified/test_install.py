import os
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "packaging/install"


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class InstallTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home, self.release = Path(tmp.name, "home dir"), Path(tmp.name, "release")
        self.home.mkdir()
        self.release.mkdir()
        for script in SCRIPTS.glob("*.sh"):
            shutil.copy(script, self.release)
        with tarfile.open(self.release / "kgirl-unified-1.tar.gz", "w:gz") as archive:
            for name in ("src/kgirl/__init__.py", "src/kgirl/unified", "src/kgirl/access_rules.py",
                         "packaging/arch/kgirl-unified.desktop", "packaging/arch/kgirl-studio.png"):
                archive.add(ROOT / name, f"kgirl-unified-1/{name}")
        self.seal()
        self.env = {"HOME": str(self.home), "PATH": "/usr/bin:/bin"}
        self.bin = self.home / ".local/bin/kgirl-unified"

    def seal(self):
        names = [p for p in sorted(self.release.iterdir()) if p.name != "SHA256SUMS"]
        (self.release / "SHA256SUMS").write_text(
            "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in names))

    def run_script(self, name, *args, code=0):
        done = subprocess.run(["bash", str(self.release / name), *args], env=self.env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False, timeout=60)
        self.assertEqual(done.returncode, code, done.stdout)
        return done.stdout

    @unittest.skipIf(os.geteuid() == 0, "the home-folder install refuses root")
    def test_install_twice_then_uninstall(self):
        for _ in range(2):
            self.run_script("install.sh", "--user", "--no-python-packages")
        done = subprocess.run([self.bin, "--version"], env=self.env, text=True, capture_output=True, check=True)
        self.assertIn("kgirl-unified", done.stdout)
        keep = self.home / ".kgirl/notes"
        keep.parent.mkdir()
        keep.write_text("mine")
        if not Path("/usr/bin/kgirl-unified").exists():
            self.run_script("uninstall.sh")
            self.assertFalse(self.bin.exists())
            self.assertEqual(list((self.home / ".local/share").glob("*kgirl*")), [])
        self.assertEqual(keep.read_text(), "mine")

    def test_changed_file_is_refused(self):
        with (self.release / "kgirl-unified-1.tar.gz").open("ab") as archive:
            archive.write(b"x")
        self.assertIn("nothing was installed", self.run_script("install.sh", "--user", code=1))
        self.assertFalse(self.bin.exists())

    @unittest.skipIf(os.geteuid() == 0, "the home-folder install refuses root")
    def test_someone_elses_command_is_not_replaced(self):
        self.bin.parent.mkdir(parents=True)
        self.bin.write_text("mine")
        self.run_script("install.sh", "--user", "--no-python-packages", code=1)
        self.assertEqual(self.bin.read_text(), "mine")

    def test_existing_voicebox_is_left_alone(self):
        (self.home / "voicebox").mkdir()
        self.assertIn("nothing was changed", self.run_script("install-voice.sh", code=1))


if __name__ == "__main__":
    unittest.main()

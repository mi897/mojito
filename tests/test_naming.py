"""docs/NAMING.md rule 8: full words in every name. Checks that shortenings already renamed out of the repository do not come
back, in file and folder names or in file contents (tracked files and new ones git does not ignore)."""
import os
import re
import subprocess
import unittest

HERE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT_EXTENSIONS = {".py", ".md", ".json", ".js", ".mjs", ".html", ".css", ".toml", ".yml", ".yaml", ".txt", ".sh", ".urdf", ""}

# shortened form -> pattern that matches it but not the full word
RENAMED = {"loco": re.compile(r"loco(?!motion)", re.IGNORECASE)}
EXEMPT_FILES = {
    "docs/LITERATURE.md",    # "Multi-Loco" is a paper's name
    "docs/NAMING.md",        # states the rule and lists what was renamed
    "tests/test_naming.py",  # this check
}
BAD_EXAMPLE = re.compile(r"not `[^`]*`")  # "`locomotion`, not `loco`" in a rule names the shortening to avoid


def repository_files():
    """Paths relative to the root, '/'-separated: tracked files plus untracked ones not ignored; None without git."""
    try:
        output = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=HERE_ROOT,
                                capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return [path for path in output.splitlines() if os.path.exists(os.path.join(HERE_ROOT, path))]


class TestFullNames(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = repository_files()
        if cls.files is None:
            raise unittest.SkipTest("needs git to list the repository's files")

    def test_no_renamed_shortening_in_paths(self):
        for short, pattern in RENAMED.items():
            offenders = [path for path in self.files if pattern.search(path)]
            self.assertEqual(offenders, [], f"'{short}' was renamed: use the full word (docs/NAMING.md rule 8)")

    def test_no_renamed_shortening_in_contents(self):
        for short, pattern in RENAMED.items():
            offenders = []
            for path in self.files:
                if path in EXEMPT_FILES or os.path.splitext(path)[1] not in TEXT_EXTENSIONS:
                    continue
                try:
                    with open(os.path.join(HERE_ROOT, path), encoding="utf-8") as file:
                        lines = file.read().splitlines()
                except UnicodeDecodeError:
                    continue
                offenders += [f"{path}:{number}" for number, line in enumerate(lines, 1) if pattern.search(BAD_EXAMPLE.sub("", line))]
            self.assertEqual(offenders, [], f"'{short}' was renamed: use the full word (docs/NAMING.md rule 8)")

    def test_catches_a_shortening(self):
        # the check itself: it must flag the shortened form and pass the full word and a quoted bad example
        pattern = RENAMED["loco"]
        self.assertTrue(pattern.search("weights/loco_policy.npz"))
        self.assertFalse(pattern.search("weights/locomotion_policy.npz"))
        self.assertFalse(pattern.search(BAD_EXAMPLE.sub("", "write `locomotion`, not `loco`")))


if __name__ == "__main__":
    unittest.main()

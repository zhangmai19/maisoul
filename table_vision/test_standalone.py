"""Self-containment checks ensuring Maisoul runs from a fresh clone without sibling repos."""

from pathlib import Path
import sys
import unittest

TOOLS = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import check_standalone


class StandaloneTests(unittest.TestCase):
    def test_repository_imports_only_declared_dependencies(self):
        self.assertGreater(check_standalone.check_imports(), 20)

    def test_bundled_weights_profile_and_scripts_are_complete(self):
        check_standalone.check_assets()


if __name__ == "__main__":
    unittest.main()

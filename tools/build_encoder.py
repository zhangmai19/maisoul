"""Build the bundled Mortal encoder for the active Python installation."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

RUNTIME = Path(__file__).resolve().parents[1] / "simulation_assistant" / "mortal_runtime" / "source"


def main():
    target = Path(sys.prefix) / "mortal-build"
    env = {**os.environ, "PYO3_PYTHON": sys.executable, "CARGO_TARGET_DIR": str(target)}
    subprocess.run(["cargo", "build", "--locked", "--release", "-p", "libriichi", "--lib"],
                   cwd=RUNTIME, env=env, check=True)
    library = {"win32": "riichi.dll", "darwin": "libriichi.dylib"}.get(sys.platform, "libriichi.so")
    extension = "libriichi" + sysconfig.get_config_var("EXT_SUFFIX")
    shutil.copyfile(target / "release" / library, Path(sysconfig.get_path("platlib")) / extension)


if __name__ == "__main__":
    main()

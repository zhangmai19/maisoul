"""Verify that Maisoul is self-contained and ready to run from a fresh clone."""

import ast
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "table_vision"), str(ROOT / "simulation_assistant")]

EXPECTED_WEIGHTS_SHA256 = "e5f6955b6f19007fd65315e53291b36994493046bc118b991b959e9dc596d660"
ALLOWED_EXTERNAL = {
    "PIL", "cv2", "libriichi", "numpy", "psutil", "riichi",
    "riichienv", "torch", "win32gui", "win32process", "windows_capture",
}
REQUIRED_TILES = {f"{rank}{suit}" for rank in range(1, 10) for suit in "mps"} | set("ESWNPFC") | {"5mr", "5pr", "5sr"}


def check_imports(root=ROOT):
    if (root / ".git").exists() and shutil.which("git"):
        files = subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "*.py"],
            text=True,
        ).splitlines()
    else:
        files = [str(path.relative_to(root)) for path in root.rglob("*.py")
                 if not any(part.startswith(".venv") or part == "vendor" for part in path.parts)]
    local_modules = {Path(path).stem for path in files} | {"mortal_runtime", "table_vision", "simulation_assistant"}
    unexpected = {}
    for rel in files:
        tree = ast.parse((root / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            else:
                continue
            for name in names:
                if name not in sys.stdlib_module_names and name not in local_modules and name not in ALLOWED_EXTERNAL:
                    unexpected.setdefault(name, []).append(rel)
    if unexpected:
        raise AssertionError(f"Unexpected external imports: {unexpected}")
    return len(files)


def check_assets(root=ROOT):
    weights = root / "weights" / "s42-inference.pth"
    if not weights.is_file():
        raise AssertionError(f"Missing bundled model weights: {weights}")
    with weights.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != EXPECTED_WEIGHTS_SHA256:
        raise AssertionError(f"Weights SHA-256 mismatch: {digest}")

    profile = root / "profiles" / "reference-features.npz"
    if not profile.is_file():
        raise AssertionError(f"Missing bundled calibration profile: {profile}")
    with np.load(profile, allow_pickle=False) as data:
        missing_tiles = REQUIRED_TILES - set(data["tile_labels"].tolist())
        if missing_tiles:
            raise AssertionError(f"Calibration profile missing tiles: {sorted(missing_tiles)}")
        for key in ("kyoku_features", "riichi_sticks_features", "honba_features", "wind_features",
                    "skip_features", "win_features"):
            if key not in data or len(data[key]) == 0:
                raise AssertionError(f"Calibration profile missing {key}")

    setup_sh = root / "tools" / "setup_vision.sh"
    if b"\r" in setup_sh.read_bytes():
        raise AssertionError("tools/setup_vision.sh contains CRLF line endings")

    from table_reader import TableReader

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with TableReader(root / "profiles", shutil.which("tesseract")) as reader:
            if len(reader.templates) != len(REQUIRED_TILES):
                raise AssertionError(f"Expected {len(REQUIRED_TILES)} tile templates, got {len(reader.templates)}")
    if caught:
        raise AssertionError(f"Unexpected warnings loading bundled profile: {[str(w.message) for w in caught]}")


def main():
    count = check_imports()
    check_assets()
    print(f"OK: {count} Python files, bundled weights (SHA-256 verified), 37-tile profile, and LF scripts verified.")


if __name__ == "__main__":
    main()

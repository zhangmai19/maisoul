"""Create and restore the pinned source submodules from local Git bundles."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ("vendor/konten-dojo", "vendor/mahjongsoul-capture")


def git(root, *arguments, offline=False):
    env = {**os.environ, "GIT_ALLOW_PROTOCOL": "file"} if offline else None
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *map(str, arguments)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            check=True, env=env,
        )
    except subprocess.CalledProcessError as error:
        raise ValueError(error.stderr.strip() or error.stdout.strip() or f"Git exited with {error.returncode}") from error
    return result.stdout.strip()


def locked_sources(root):
    pins = {}
    for name in SOURCES:
        entry = git(root, "ls-tree", "HEAD", "--", name)
        mode, kind, commit, _ = entry.split(maxsplit=3)
        if mode != "160000" or kind != "commit":
            raise ValueError(f"{name} does not point to a locked submodule commit")
        pins[name] = commit
    return pins


def digest(file_path):
    checksum = sha256()
    with file_path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def verify_bundle(root, file_path, commit):
    heads = git(root, "bundle", "list-heads", file_path, "HEAD")
    if heads.split() != [commit, "HEAD"]:
        raise ValueError(f"Bundle HEAD does not match the locked commit: {file_path.name}")
    git(root, "bundle", "verify", file_path)


def create(root, destination):
    if destination.exists():
        raise ValueError(f"Choose a new backup directory. Already exists: {destination}")
    pins = locked_sources(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".source-backup-", dir=destination.parent) as temp:
        staging = Path(temp) / "source-backup"
        staging.mkdir()
        entries = {}
        for name, commit in pins.items():
            source = root / name
            if not (source / ".git").exists() or git(source, "rev-parse", "HEAD") != commit:
                raise ValueError(f"Initialize {name} at {commit} before backing it up")
            if git(source, "rev-parse", "--is-shallow-repository") != "false":
                raise ValueError(f"Fetch the full Git history of {name} before creating the backup")
            filename = f"{source.name}-{commit[:12]}.bundle"
            output = staging / filename
            git(source, "bundle", "create", output, "HEAD")
            verify_bundle(root, output, commit)
            entries[name] = {"commit": commit, "bundle": filename, "sha256": digest(output)}
        (staging / "manifest.json").write_text(
            json.dumps({"version": 1, "sources": entries}, indent=2) + "\n", encoding="utf-8",
        )
        staging.rename(destination)
    print(f"Saved two verified bundles in {destination}")


def restore(root, source_backup):
    manifest = json.loads((source_backup / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("version") != 1:
        raise ValueError("Unrecognized backup manifest version")

    pending = []
    for name, commit in locked_sources(root).items():
        path = root / name
        if (path / ".git").exists():
            if git(path, "rev-parse", "HEAD") != commit or git(path, "status", "--porcelain"):
                raise ValueError(f"{name} already contains a different revision or local changes. Use a clean checkout.")
            print(f"{name}: already at {commit[:12]}")
            continue
        if path.exists() and any(path.iterdir()):
            raise ValueError(f"{name} is not empty. Use a clean checkout.")

        entry = manifest.get("sources", {}).get(name, {})
        filename = f"{path.name}-{commit[:12]}.bundle"
        if entry.get("commit") != commit or entry.get("bundle") != filename:
            raise ValueError(f"The backup does not contain {name} at {commit}")
        bundle = source_backup / filename
        if digest(bundle) != entry.get("sha256"):
            raise ValueError(f"Checksum mismatch: {bundle}")
        verify_bundle(root, bundle, commit)
        pending.append((name, commit, bundle))

    for name, commit, bundle in pending:
        git(root, "submodule", "init", "--", name, offline=True)
        git(root, "-c", f"submodule.{name}.url={bundle}", "submodule", "update",
            "--init", "--checkout", "--no-fetch", "--", name, offline=True)
        if git(root / name, "rev-parse", "HEAD") != commit:
            raise ValueError(f"Unexpected revision after restoring {name}")
        git(root, "submodule", "sync", "--", name, offline=True)
        print(f"{name}: restored {commit[:12]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("create", "restore"))
    parser.add_argument("backup_directory", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT, help="Maisoul checkout")
    args = parser.parse_args()
    try:
        action = create if args.mode == "create" else restore
        action(args.root.resolve(), args.backup_directory.resolve())
    except (OSError, ValueError, KeyError) as error:
        print(f"Source backup: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

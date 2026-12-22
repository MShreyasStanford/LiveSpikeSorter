"""Which launcher and which LiveSpikeSorter.exe the `lss` command uses.

Shown in the launcher's status line, printed at startup, and by `lss --where`.
Standard library only, so `lss --where` answers without loading the GUI.
"""
import os
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

LAUNCHER = Path(__file__).resolve().with_name("run_lss.py")
REPO_ROOT = LAUNCHER.parents[2]
EXE_NAME = "LiveSpikeSorter.exe"
BUILD_DIR = REPO_ROOT / "bin" / "build"
PREBUILT_DIR = REPO_ROOT / "bin" / "prebuilt"
RELEASE_ZIP_URL = "https://github.com/MShreyasStanford/LiveSpikeSorter/releases/download/main-build/LiveSpikeSorter-win64.zip"
RELEASE_BRANCH = "origin/main"      # what release.yml builds the zip from
# Files that end up in the exe (git pathspecs, matched in every folder)
CPP_FILES = ["*.cpp", "*.c", "*.cu", "*.h", "*.hpp", "*.rc", "LiveSpikeSorter.vcxproj"]


@dataclass
class SorterExe:
    path: Path
    source: str                 # "LSS_EXE", "build" or "prebuilt"
    version: Optional[str]
    built: Optional[float]      # link time, Unix seconds

    def describe(self):
        """e.g. 'prebuilt, 2026-12-04 12:12'"""
        if self.built is None:
            return self.source
        return self.source + time.strftime(", %Y-%m-%d %H:%M", time.localtime(self.built))


def exe_candidates():
    """(source, path) in the order they are tried."""
    candidates = [("build", BUILD_DIR / EXE_NAME), ("prebuilt", PREBUILT_DIR / EXE_NAME)]
    if os.environ.get("LSS_EXE"):
        candidates.insert(0, ("LSS_EXE", Path(os.environ["LSS_EXE"])))
    return candidates


def find_lss_exe():
    """LSS_EXE if set, else a local source build (bin/build), else a downloaded
    release (bin/prebuilt). None if there is no exe."""
    for source, path in exe_candidates():
        if path.is_file():
            try:
                data = path.read_bytes()
            except OSError:     # e.g. still being written by a build
                data = b""
            return SorterExe(path, source, _exe_version(data), _link_time(data))
    return None


def missing_exe_message():
    # Locations used before bin/build and bin/prebuilt
    old = [p for p in (REPO_ROOT / "x64" / "RELEASE" / EXE_NAME, REPO_ROOT / "bin" / EXE_NAME) if p.is_file()]
    hint = (f"\nFound an exe in an old location ({old[0]}). Rebuild from source, or move a downloaded "
            f"release's files into {PREBUILT_DIR}.") if old else ""
    return (f"{EXE_NAME} not found. Download {RELEASE_ZIP_URL} and extract its files into "
            f"{PREBUILT_DIR}, or build it from source. "
            f"Looked in:\n  " + "\n  ".join(str(p) for _, p in exe_candidates()) + hint)


def _exe_version(data):
    """Version marker that main.cpp compiles into the exe."""
    i = data.find(b"LSS_VERSION=")
    if i < 0:
        return None
    return data[i + len(b"LSS_VERSION="):data.find(b"\0", i)].decode("ascii", "replace")


def _link_time(data):
    """When the exe was linked, from its PE header. Unlike the file's own date,
    downloading, extracting or copying the exe does not change it."""
    try:
        pe = struct.unpack_from("<I", data, 0x3C)[0]
        if data[pe:pe + 4] != b"PE\0\0":
            return None
        return float(struct.unpack_from("<I", data, pe + 8)[0]) or None
    except struct.error:
        return None


def _git(*args):
    """Output of a git command in this checkout, or None if it fails (no git, not a clone, ...)."""
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=10,
                             env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def cpp_changes_since_build(exe) -> List[str]:
    """C++ files in this checkout that differ from what the exe was built from.
    Empty if there are none, or if it can't be determined."""
    if exe.built is None:
        return []
    path = exe.path.resolve()
    if path.is_relative_to(PREBUILT_DIR):
        # The zip doesn't record its commit, so take the release branch as it was at build time.
        base = _git("rev-list", "-1", "--first-parent", f"--before={int(exe.built)}", RELEASE_BRANCH)
        changed = _git("diff", "--name-only", base, "--", *CPP_FILES) if base else None
        return changed.splitlines() if changed else []
    if path.is_relative_to(REPO_ROOT):
        # Built here, possibly from uncommitted code: look for files saved after the build.
        files = _git("ls-files", "--cached", "--others", "--exclude-standard", "--", *CPP_FILES)
        return [f for f in (files or "").splitlines()
                if (REPO_ROOT / f).is_file() and (REPO_ROOT / f).stat().st_mtime > exe.built]
    return []       # LSS_EXE from somewhere else: its source is unknown


def exe_warnings(exe) -> List[str]:
    warnings = []
    version_file = REPO_ROOT / "VERSION"
    if version_file.is_file():
        repo_version = version_file.read_text().strip()
        if exe.version != repo_version:
            warnings.append(f"The exe is version {exe.version or 'unknown'}, but this checkout is "
                            f"{repo_version}. Download the matching release or rebuild.")
    changed = cpp_changes_since_build(exe)
    if changed:
        shown = ", ".join(changed[:5]) + (f" and {len(changed) - 5} more" if len(changed) > 5 else "")
        warnings.append(f"C++ code in this checkout differs from what the exe was built from ({shown}). "
                        f"Those changes have no effect until you rebuild (see README.md).")
    return warnings


def print_install(exe):
    """Print which exe and launcher are in use, plus any warnings."""
    if exe:
        print(f"Sorter:   {exe.path} ({exe.describe()})")
    else:
        print("Sorter:   NOT FOUND")
    print(f"Launcher: {LAUNCHER}")
    if exe:
        for warning in exe_warnings(exe):
            print(f"WARNING: {warning}")
    else:
        print(f"ERROR: {missing_exe_message()}")

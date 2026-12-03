"""Prepare a Google Colab runtime for the course: the packages and, for plan B, a model.

A Colab runtime is a rented computer that starts empty every time. The notebooks copy
the repository onto it with ``git clone`` and then call ``install_packages``. The
function installs the course package with pip and tells pip to leave alone every
package that Colab already brought along: replacing a package that is in use would force
a restart of the runtime in the middle of the course.

This module uses the Python standard library only, because it runs before anything is
installed.
"""

from __future__ import annotations

import importlib
import importlib.util
import re
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
# Importable names of the packages that Colab does not bring along.
NEEDED = ("pypdf", "pdfplumber", "docx")
LOCAL_MODEL_PACKAGES = ("onnxruntime", "tokenizers")
_PLAIN_VERSION = re.compile(r"^[0-9]+(\.[0-9A-Za-z]+)*([+][0-9A-Za-z.]+)?$")
_PLAIN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
# What the last installation did, in one line, for the compatibility report.
LAST_INSTALL = ""


def installed() -> dict[str, str]:
    """Return every installed package with the version that pip sees, names in lower case."""
    found: dict[str, str] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"] if dist.metadata else None
        if name:  # listed twice (as numpy in Colab): keep the first entry, the one pip uses
            found.setdefault(name.lower().replace("_", "-"), dist.version)
    return found


def write_constraints(packages: dict[str, str]) -> Path:
    """Write ``name==version`` for every installed package to a temporary file.

    pip reads the file as a constraint: it may add packages, but it must keep these
    versions. Entries that pip could not read as a plain version are left out.
    """
    lines = [
        f"{name}=={version}"
        for name, version in sorted(packages.items())
        if _PLAIN_NAME.match(name) and _PLAIN_VERSION.match(version) and name != "pe-rag"
    ]
    handle = tempfile.NamedTemporaryFile(  # noqa: SIM115 (pip reads the file after we close it)
        "w", suffix=".txt", prefix="installed_", delete=False, encoding="utf-8"
    )
    with handle:
        handle.write("\n".join(lines) + "\n")
    return Path(handle.name)


def _pip(arguments: list[str], verbose: bool) -> bool:
    """Run pip with the Python of this session; return True if it succeeded."""
    command = [sys.executable, "-m", "pip", "install", "--quiet", *arguments]
    if verbose:
        shown = " ".join(["pip", *command[3:]]).replace(tempfile.gettempdir(), "/tmp")
        print(f"$ {shown}")
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0 and verbose:
        print(result.stderr.strip()[-600:])
    return result.returncode == 0


def _install(arguments: list[str], before: dict[str, str], verbose: bool) -> bool:
    """Install with the preinstalled packages as constraint; without it if that fails.

    Returns:
        True if pip kept every preinstalled package, False if it needed the second try.
    """
    constraints = write_constraints(before)
    kept = _pip([*arguments, "--constraint", str(constraints)], verbose)
    if not kept:
        print("Note: pip could not keep every preinstalled package; installing without limit.")
        if not _pip(arguments, verbose=True):
            raise RuntimeError(
                "pip could not install the packages. Check the network connection of the "
                "runtime and run the cell again."
            )
    importlib.invalidate_caches()  # let this session see the new packages
    return kept


def _changed(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Return the preinstalled packages whose version changed, as ``name old -> new``."""
    return sorted(
        f"{name} {before[name]} -> {version}"
        for name, version in after.items()
        if name in before and before[name] != version and name != "pe-rag"
    )


def _warn_if_in_use(changed: list[str]) -> None:
    """Ask for a restart when pip replaced a package that this session already imported."""
    in_use = [line.split()[0] for line in changed if line.split()[0] in sys.modules]
    if in_use:
        print(
            f"Restart needed: pip replaced {', '.join(in_use)}, which this session has "
            "already loaded. Choose Runtime > Restart session, then run the notebook again "
            "from its first cell."
        )


def _report(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Print what the installation added or changed and return the added packages."""
    added = [f"{name} {version}" for name, version in after.items() if name not in before]
    changed = _changed(before, after)
    print(f"Added {len(added)} packages: {', '.join(sorted(added)) or 'none'}")
    if changed:
        print(f"Changed {len(changed)} preinstalled packages: {', '.join(sorted(changed))}")
    else:
        print(f"Unchanged: the {len(before)} packages that were already installed")
    return added


def install_packages(verbose: bool = False) -> list[str]:
    """Install the course package and what it needs into the running session.

    The call does nothing when everything is in place, so a notebook can run it again
    at any time. It is the equivalent of two shell commands::

        pip freeze > installed.txt
        pip install --editable <repository> --constraint installed.txt

    Args:
        verbose: Print the pip command and the packages that were added.

    Returns:
        The added packages as ``name version``; empty if nothing had to be installed.
    """
    global LAST_INSTALL
    before = installed()
    ready = "pe-rag" in before and all(importlib.util.find_spec(n) for n in NEEDED)
    if ready:
        print("Packages ready: nothing to install.")
        LAST_INSTALL = LAST_INSTALL or "nothing to install, the packages were in place"
        return []
    if verbose:
        print(f"{len(before)} packages are already installed on this computer.")
    kept = _install(["--editable", str(REPO_DIR)], before, verbose)
    after = installed()
    changed = _changed(before, after)
    added = [f"{name} {version}" for name, version in after.items() if name not in before]
    LAST_INSTALL = (
        f"{len(added)} packages added; "
        + (f"changed: {', '.join(changed)}" if changed else "no preinstalled package changed")
        + ("" if kept else "; pip needed a second try without the constraint")
    )
    if verbose:
        added = _report(before, after)
    else:
        print(f"Packages ready: {len(added)} added, {len(before)} already installed.")
    _warn_if_in_use(changed)
    return added


def install_local_model(verbose: bool = False) -> bool:
    """Plan B without the API: install ONNX Runtime and fetch the local embedding model.

    The offline mode embeds texts with a small model on the runtime itself. The download
    is about 90 MB and comes from Hugging Face.

    Args:
        verbose: Print the pip command.

    Returns:
        True if the local model is ready.
    """
    if not all(importlib.util.find_spec(name) for name in LOCAL_MODEL_PACKAGES):
        _install(list(LOCAL_MODEL_PACKAGES), installed(), verbose)
    from pe_rag.download_models import download

    return download("all-MiniLM-L6-v2")

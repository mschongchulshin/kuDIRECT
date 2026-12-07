"""Import of the repository package kudirect for the driver and its worker processes.

The driver lives in analysis/benchmark of the repository; when src/kudirect of the repository exists, src/ is put first on
sys.path, so that the repository copy is imported even where another kudirect is installed. Set KUDIRECT_USE_INSTALLED=1 to
import the installed package instead (pip install -e . from the repository root installs the same files)."""
import hashlib
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SRC = os.path.join(REPO, "src")


def import_kudirect():
    if os.environ.get("KUDIRECT_USE_INSTALLED") != "1" and os.path.isdir(os.path.join(SRC, "kudirect")):
        if not sys.path or os.path.normcase(os.path.abspath(sys.path[0])) != os.path.normcase(SRC):
            sys.path.insert(0, SRC)
    import kudirect
    return kudirect


def package_record(kd):
    """version, location and SHA-256 of every module file of the imported kudirect"""
    src = os.path.dirname(kd.__file__)
    files = {}
    for f in sorted(os.listdir(src)):
        if f.endswith(".py"):
            with open(os.path.join(src, f), "rb") as fh:
                files[f] = hashlib.sha256(fh.read()).hexdigest()
    return dict(version=kd.__version__, location=src, files_sha256=files,
                repository_src=os.path.normcase(src).startswith(os.path.normcase(SRC)))

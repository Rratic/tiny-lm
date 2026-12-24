"""Package the source and instructions, with optional logs for offline plotting."""

import argparse
from zipfile import ZIP_DEFLATED, ZipFile

from src.paths import OUTPUT, RESULTS, ROOT, RunFiles

ARCHIVE = OUTPUT / "submission.zip"


def inputs(with_results=False):
    """Include generated logs only when explicitly requested."""
    yield ROOT / "README.md"
    yield ROOT / "requirements.txt"
    for package in ("src", "reporting"):
        yield from sorted((ROOT / package).rglob("*.py"))
    if not with_results:
        return
    from src.experiments import ALL

    yield RESULTS / "attention.json"
    for exp in ALL:
        yield from RunFiles(RESULTS / exp.name).logs


def build(with_results=False):
    files = {p.relative_to(ROOT).as_posix(): p for p in inputs(with_results)}
    OUTPUT.mkdir(exist_ok=True)
    tmp = ARCHIVE.with_suffix(".zip.tmp")
    try:
        with ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=9) as archive:
            for name, path in files.items():
                archive.write(path, name)
        with ZipFile(tmp) as archive:
            if archive.namelist() != list(files) or archive.testzip() is not None:
                raise ValueError("Archive verification failed.")
        tmp.replace(ARCHIVE)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Saved {ARCHIVE} ({len(files)} files, {ARCHIVE.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-results", action="store_true", help="Include logs for offline plotting")
    build(parser.parse_args().with_results)

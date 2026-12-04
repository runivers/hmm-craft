"""
Check that each Windows wheel carries a C++ runtime at least as new as the
build tools of its extension modules.

usage: python -I scripts/check_windows_runtime.py PATH [PATH ...]

Each PATH is a wheel or a directory whose *.whl files are read. Every .pyd
member is an extension module; the linker version in its PE optional header
is the toolset that built it, and the wheel's toolset is the newest of them.
Every member whose file name starts with msvcp140 and ends in .dll is a copy
of the C++ runtime; its version is the file version of its version resource.
A wheel fails when it holds no module, no runtime, or a runtime whose version
is older, in its first two numbers, than the toolset: Microsoft requires the
runtime to be at least as new as the newest build tools used for any
component. Names are matched without regard to case.

Exit status: 0 when every wheel passes, 1 when one fails (each failure printed
to standard error), 2 on a usage error, a PATH with no wheel, a file that is
not a zip, or a member that is not a PE file or has no version resource (an
error outranks a failure). Standard library only.
"""

import argparse
import pathlib
import sys
import zipfile
import zlib

# The key of a VS_VERSIONINFO block, UTF-16 with its terminating NUL. The
# VS_FIXEDFILEINFO follows the block's 6-byte header, this 32-byte key and 2
# bytes of padding to a 4-byte boundary: 34 bytes after the key's start.
VERSION_KEY = "VS_VERSION_INFO\0".encode("utf-16-le")
FIXED_OFFSET = 34
FIXED_SIGNATURE = 0xFEEF04BD
FIXED_STRUC_VERSION = 0x00010000
OPTIONAL_MAGICS = (0x10B, 0x20B)  # PE32, PE32+


class CheckError(Exception):
    """A file or member that cannot be read (exit status 2)."""


def _uint(data, offset, size):
    return int.from_bytes(data[offset : offset + size], "little")


def linker_version(data):
    """Return the (major, minor) linker version of the PE file ``data``.

    Raises ``ValueError`` when ``data`` is not a whole PE header.
    """
    if data[:2] != b"MZ":
        raise ValueError("no MZ signature")
    if len(data) < 0x40:
        raise ValueError("shorter than a DOS header")
    pe = _uint(data, 0x3C, 4)
    if data[pe : pe + 4] != b"PE\0\0":
        raise ValueError(f"no PE signature at offset {pe:#x}")
    optional = pe + 24
    if len(data) < optional + 4:
        raise ValueError("no optional header")
    magic = _uint(data, optional, 2)
    if magic not in OPTIONAL_MAGICS:
        raise ValueError(f"optional header magic {magic:#x}")
    return data[optional + 2], data[optional + 3]


def file_version(data):
    """Return the four-part file version of the version resource in
    ``data``.

    The first ``VS_VERSION_INFO`` key followed by a ``VS_FIXEDFILEINFO``
    signature gives it. Raises ``ValueError`` when there is none.
    """
    start = data.find(VERSION_KEY)
    while start >= 0:
        fixed = start + FIXED_OFFSET
        if (
            len(data) >= fixed + 16
            and _uint(data, fixed, 4) == FIXED_SIGNATURE
            and _uint(data, fixed + 4, 4) == FIXED_STRUC_VERSION
        ):
            ms = _uint(data, fixed + 8, 4)
            ls = _uint(data, fixed + 12, 4)
            return ms >> 16, ms & 0xFFFF, ls >> 16, ls & 0xFFFF
        start = data.find(VERSION_KEY, start + 1)
    raise ValueError("no version resource")


def _is_runtime(name):
    base = name.rsplit("/", 1)[-1].lower()
    return base.startswith("msvcp140") and base.endswith(".dll")


def _dotted(version):
    return ".".join(map(str, version))


def check_wheel(path):
    """Check the wheel at ``path``; return (stdout lines, failure lines).

    The stdout lines are the modules', then the runtimes', each sorted by
    member name, then the ``ok`` line when the wheel passes.

    Raises ``CheckError`` when the wheel or one of its members cannot be
    read.
    """
    wheel = path.name
    module_lines = []
    runtime_lines = []
    modules = []
    runtimes = []
    try:
        with zipfile.ZipFile(path) as zf:
            for name in sorted(zf.namelist()):
                is_module = name.lower().endswith(".pyd")
                if not is_module and not _is_runtime(name):
                    continue
                data = zf.read(name)
                try:
                    linker = linker_version(data)
                    if not is_module:
                        version = file_version(data)
                except ValueError as exc:
                    raise CheckError(f"{wheel}: {name}: {exc}") from exc
                if is_module:
                    modules.append(linker)
                    module_lines.append(
                        f"{wheel}: {name}: built with toolset "
                        f"{_dotted(linker)}"
                    )
                else:
                    runtimes.append((name, version))
                    runtime_lines.append(
                        f"{wheel}: {name}: version {_dotted(version)}"
                    )
    except (OSError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
        raise CheckError(f"cannot read {path}: {exc}") from exc
    out = module_lines + runtime_lines
    failures = []
    if not modules:
        failures.append(f"{wheel}: no extension module (.pyd)")
    if not runtimes:
        failures.append(f"{wheel}: no msvcp140 DLL")
    if failures:
        return out, failures
    toolset = max(modules)
    for name, version in runtimes:
        if version[:2] < toolset:
            failures.append(
                f"{wheel}: {name}: version {_dotted(version)} is older "
                f"than toolset {_dotted(toolset)}"
            )
    if not failures:
        out.append(f"{wheel}: ok, runtime at least toolset {_dotted(toolset)}")
    return out, failures


def wheels(path):
    """Return the wheels ``path`` names: itself, or a directory's, sorted."""
    if path.is_dir():
        found = sorted(p for p in path.glob("*.whl") if p.is_file())
        if not found:
            raise CheckError(f"{path}: no wheel")
        return found
    return [path]


def main(argv):
    """Run the check; return the exit status."""
    parser = argparse.ArgumentParser(
        usage="python -I scripts/check_windows_runtime.py PATH [PATH ...]",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument("paths", nargs="+", type=pathlib.Path)
    args = parser.parse_args(argv)
    status = 0
    for arg in args.paths:
        try:
            found = wheels(arg)
        except CheckError as exc:
            print(f"check_windows_runtime: {exc}", file=sys.stderr)
            status = 2
            continue
        for path in found:
            try:
                out, failures = check_wheel(path)
            except CheckError as exc:
                print(f"check_windows_runtime: {exc}", file=sys.stderr)
                status = 2
                continue
            # Flushed, so that in a CI log a wheel's versions come before
            # its failure lines on the unbuffered standard error.
            for line in out:
                print(line, flush=True)
            for line in failures:
                print(line, file=sys.stderr)
            if failures:
                status = max(status, 1)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

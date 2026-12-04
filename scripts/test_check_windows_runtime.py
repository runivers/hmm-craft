"""
Tests of ``scripts/check_windows_runtime.py``, a Windows wheel's C++ runtime
against the toolset of its extension modules.

Each case writes a wheel with ``zipfile`` into a temporary directory. Its
members are minimal PE files built here byte by byte: the DOS and PE
signatures, a COFF header, an optional header holding the linker version
and, for a runtime, a ``VS_VERSIONINFO`` resource holding the file version.
The versions are synthetic. Nothing is built or downloaded.

Run with ``python -m pytest scripts/test_check_windows_runtime.py``.
"""

import pathlib
import struct
import subprocess
import sys
import zipfile

import check_windows_runtime as check
import pytest

SCRIPT = pathlib.Path(check.__file__).resolve()
WHEEL = "pkg-1.0-cp312-cp312-win_amd64.whl"
MOD_A = "pkg/_a.cp312-win_amd64.pyd"
MOD_B = "pkg/_b.cp312-win_amd64.pyd"
RUNTIME = "pkg.libs/msvcp140-0123abcd.dll"
KEY = "VS_VERSION_INFO\0".encode("utf-16-le")


def _version_info(version, signature=0xFEEF04BD):
    """A ``VS_VERSIONINFO`` block: its 6-byte header, the 32-byte key, 2
    bytes of padding, then the ``VS_FIXEDFILEINFO`` (13 ``uint32``)."""
    major, minor, build, revision = version
    fixed = struct.pack(
        "<4I",
        signature,
        0x00010000,
        (major << 16) | minor,
        (build << 16) | revision,
    )
    fixed += bytes(52 - len(fixed))
    header = struct.pack("<3H", 6 + len(KEY) + 2 + len(fixed), 52, 0)
    return header + KEY + b"\0\0" + fixed


def _pe(linker=(14, 36), version=None, *, prefix=b"", resource=None):
    """A minimal 64-bit PE file whose optional header holds ``linker``.

    With ``version``, a ``VS_VERSIONINFO`` for it follows, aligned to 4
    bytes, after ``prefix``; ``resource`` replaces that block with other
    bytes.
    """
    data = b"MZ" + bytes(58) + struct.pack("<I", 0x40)
    data += b"PE\0\0" + struct.pack("<H", 0x8664) + bytes(18)
    data += struct.pack("<H2B", 0x20B, *linker) + bytes(236)
    data += prefix
    data += bytes(-len(data) % 4)
    if resource is not None:
        data += resource
    elif version is not None:
        data += _version_info(version)
    return data + bytes(16)


def _wheel(path, members):
    """Write a wheel at ``path`` holding ``members`` (name: bytes)."""
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def _members(runtime=(14, 36, 1001, 0), modules=((14, 36), (14, 36))):
    """Two modules with the given linker versions and one runtime."""
    members = {
        MOD_A: _pe(modules[0]),
        MOD_B: _pe(modules[1]),
    }
    if runtime is not None:
        members[RUNTIME] = _pe((14, 36), runtime)
    return members


def _older(wheel, member, version, toolset="14.36"):
    """The failure line for a runtime older than the toolset."""
    return (
        f"{wheel}: {member}: version {version} is older than toolset {toolset}"
    )


def _run(*paths):
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), *map(str, paths)],
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("runtime", "modules", "toolset"),
    [
        pytest.param((14, 36, 1001, 0), ((14, 36), (14, 36)), "14.36",
                     id="equal"),
        pytest.param((14, 36, 0, 0), ((14, 36), (14, 36)), "14.36",
                     id="build-number-not-compared"),
        pytest.param((14, 36, 1001, 0), ((14, 34), (14, 34)), "14.34",
                     id="runtime-newer"),
    ],
)  # fmt: skip
def test_a_runtime_at_least_the_toolset_passes_and_prints_both(
    tmp_path, runtime, modules, toolset
):
    """Exit 0; one line per module and per runtime, then the ``ok`` line."""
    wheel = _wheel(tmp_path / WHEEL, _members(runtime, modules))
    result = _run(wheel)
    assert result.returncode == 0, result.stderr
    version = ".".join(map(str, runtime))
    a, b = (".".join(map(str, linker)) for linker in modules)
    assert result.stdout.splitlines() == [
        f"{WHEEL}: {MOD_A}: built with toolset {a}",
        f"{WHEEL}: {MOD_B}: built with toolset {b}",
        f"{WHEEL}: {RUNTIME}: version {version}",
        f"{WHEEL}: ok, runtime at least toolset {toolset}",
    ]
    assert result.stderr == ""


def test_a_runtime_older_than_the_toolset_fails_and_names_both(tmp_path):
    """Exit 1; stderr names the wheel, the runtime and both versions."""
    members = _members((14, 22, 2002, 0), ((14, 36), (14, 36)))
    result = _run(_wheel(tmp_path / WHEEL, members))
    assert result.returncode == 1
    assert result.stderr.splitlines() == [
        _older(WHEEL, RUNTIME, "14.22.2002.0")
    ]
    assert f"{WHEEL}: {RUNTIME}: version 14.22.2002.0" in result.stdout
    assert "ok" not in result.stdout


def test_a_runtime_of_an_older_major_version_fails(tmp_path):
    """A larger minor number does not make up for a smaller major one."""
    members = _members((13, 40, 1001, 0), ((14, 36), (14, 36)))
    result = _run(_wheel(tmp_path / WHEEL, members))
    assert result.returncode == 1
    assert result.stderr.splitlines() == [
        _older(WHEEL, RUNTIME, "13.40.1001.0")
    ]


def test_the_newest_module_sets_the_toolset(tmp_path):
    """The first module (sorted by name) is the older one: the runtime is
    newer than it and older than the second, and fails."""
    members = _members((14, 28, 3003, 1), ((14, 22), (14, 36)))
    result = _run(_wheel(tmp_path / WHEEL, members))
    assert result.returncode == 1
    assert result.stderr.splitlines() == [
        _older(WHEEL, RUNTIME, "14.28.3003.1")
    ]


@pytest.mark.parametrize(
    ("members", "line"),
    [
        pytest.param(
            _members(runtime=None), "no msvcp140 DLL", id="no-runtime"
        ),
        pytest.param(
            {RUNTIME: _pe((14, 36), (14, 36, 1, 0))},
            "no extension module (.pyd)",
            id="no-module",
        ),
    ],
)
def test_a_wheel_without_module_or_runtime_fails(tmp_path, members, line):
    """A wheel with nothing to compare fails; it never passes silently."""
    result = _run(_wheel(tmp_path / WHEEL, members))
    assert result.returncode == 1
    assert result.stderr.splitlines() == [f"{WHEEL}: {line}"]
    assert "ok" not in result.stdout


def test_every_runtime_is_checked_and_only_the_older_one_named(tmp_path):
    """Two copies of the runtime: the one older than the toolset fails."""
    second = "pkg.libs/msvcp140_1-4567cdef.dll"
    members = _members()
    members[second] = _pe((14, 36), (14, 22, 2002, 0))
    result = _run(_wheel(tmp_path / WHEEL, members))
    assert result.returncode == 1
    assert result.stderr.splitlines() == [
        _older(WHEEL, second, "14.22.2002.0")
    ]
    assert f"{WHEEL}: {RUNTIME}: version 14.36.1001.0" in result.stdout


def test_names_are_matched_without_regard_to_case(tmp_path):
    """``_A.PYD`` is a module and ``MSVCP140-0123ABCD.DLL`` a runtime."""
    module = "PKG/_A.CP312-WIN_AMD64.PYD"
    runtime = "PKG.LIBS/MSVCP140-0123ABCD.DLL"
    members = {module: _pe((14, 36)), runtime: _pe((14, 36), (14, 36, 1, 0))}
    result = _run(_wheel(tmp_path / WHEEL, members))
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        f"{WHEEL}: {module}: built with toolset 14.36",
        f"{WHEEL}: {runtime}: version 14.36.1.0",
        f"{WHEEL}: ok, runtime at least toolset 14.36",
    ]


def test_a_directory_is_read_in_order_and_every_wheel_is_checked(tmp_path):
    """The wheels of a directory are read sorted; a failure does not stop
    the next wheel, whose ``ok`` line is still printed."""
    bad = "a-1.0-cp312-cp312-win_amd64.whl"
    good = "b-1.0-cp312-cp312-win_amd64.whl"
    _wheel(tmp_path / bad, _members((14, 22, 2002, 0)))
    _wheel(tmp_path / good, _members())
    (tmp_path / "notes.txt").write_text("not a wheel\n")
    result = _run(tmp_path)
    assert result.returncode == 1
    assert result.stderr.splitlines() == [_older(bad, RUNTIME, "14.22.2002.0")]
    lines = result.stdout.splitlines()
    assert lines[-1] == f"{good}: ok, runtime at least toolset 14.36"
    assert lines[0].startswith(f"{bad}: ")
    assert sum(line.endswith(": ok, runtime at least toolset 14.36")
               for line in lines) == 1  # fmt: skip


def test_a_stray_key_before_the_resource_is_skipped(tmp_path):
    """A ``VS_VERSION_INFO`` key not followed by the signature is passed
    over; the next one gives the version."""
    runtime = _pe((14, 36), (14, 36, 7, 3), prefix=KEY + bytes(64))
    members = {MOD_A: _pe((14, 36)), RUNTIME: runtime}
    result = _run(_wheel(tmp_path / WHEEL, members))
    assert result.returncode == 0, result.stderr
    assert f"{WHEEL}: {RUNTIME}: version 14.36.7.3" in result.stdout.split(
        "\n"
    )


def _bad_members(kind):
    members = _members()
    if kind == "module-without-mz":
        members[MOD_A] = b"XY" + _pe()[2:]
    elif kind == "module-without-pe-signature":
        data = bytearray(_pe())
        data[0x40:0x44] = b"NE\0\0"
        members[MOD_A] = bytes(data)
    elif kind == "runtime-without-version":
        members[RUNTIME] = _pe((14, 36))
    elif kind == "key-without-signature":
        members[RUNTIME] = _pe(
            (14, 36), resource=_version_info((14, 36, 1, 0), signature=0)
        )
    return members


@pytest.mark.parametrize(
    ("kind", "member"),
    [
        ("module-without-mz", MOD_A),
        ("module-without-pe-signature", MOD_A),
        ("runtime-without-version", RUNTIME),
        ("key-without-signature", RUNTIME),
    ],
)
def test_a_member_that_cannot_be_read_is_an_error(tmp_path, kind, member):
    """Exit 2, naming the wheel and the member: never a pass."""
    result = _run(_wheel(tmp_path / WHEEL, _bad_members(kind)))
    assert result.returncode == 2
    assert f"{WHEEL}: {member}: " in result.stderr
    assert "ok" not in result.stdout


def test_a_directory_without_a_wheel_is_an_error(tmp_path):
    """Exit 2, naming the directory."""
    (tmp_path / "notes.txt").write_text("not a wheel\n")
    result = _run(tmp_path)
    assert result.returncode == 2
    assert str(tmp_path) in result.stderr
    assert "no wheel" in result.stderr


@pytest.mark.parametrize("name", [WHEEL, "missing.whl"])
def test_a_file_that_is_not_a_zip_is_an_error(tmp_path, name):
    """Exit 2 for a file that is not a zip and for a path that does not
    exist, naming it."""
    path = tmp_path / name
    if name == WHEEL:
        path.write_bytes(b"not a zip")
    result = _run(path)
    assert result.returncode == 2
    assert name in result.stderr


def test_no_path_is_a_usage_error():
    """Exit 2 without an argument."""
    result = _run()
    assert result.returncode == 2
    assert "usage" in result.stderr


@pytest.mark.parametrize(
    ("bad", "broken"),
    [
        pytest.param("a-1.0-cp312-cp312-win_amd64.whl",
                     "b-1.0-cp312-cp312-win_amd64.whl", id="failure-first"),
        pytest.param("b-1.0-cp312-cp312-win_amd64.whl",
                     "a-1.0-cp312-cp312-win_amd64.whl", id="error-first"),
    ],
)  # fmt: skip
def test_an_error_outranks_a_failure(tmp_path, bad, broken):
    """A wheel fails and another cannot be read, in either order: exit 2,
    both reported."""
    _wheel(tmp_path / bad, _members((14, 22, 2002, 0)))
    (tmp_path / broken).write_bytes(b"not a zip")
    result = _run(tmp_path)
    assert result.returncode == 2
    assert _older(bad, RUNTIME, "14.22.2002.0") in result.stderr
    assert broken in result.stderr


@pytest.mark.parametrize("linker", [(14, 36), (14, 0), (6, 255)])
def test_linker_version_reads_the_optional_header(linker):
    """The two bytes after the optional header's magic."""
    assert check.linker_version(_pe(linker)) == linker


def test_linker_version_reads_a_32_bit_optional_header():
    """Magic ``0x10B`` (PE32) is accepted as well as ``0x20B`` (PE32+)."""
    data = bytearray(_pe((14, 35)))
    data[0x58:0x5A] = struct.pack("<H", 0x10B)
    assert check.linker_version(bytes(data)) == (14, 35)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        pytest.param(b"", "no MZ signature", id="empty"),
        pytest.param(b"MZ" + bytes(10), "shorter than", id="short"),
        pytest.param(_pe()[:0x44], "no optional header", id="no-optional"),
        pytest.param(
            _pe()[:0x58] + struct.pack("<H", 0x107) + _pe()[0x5A:],
            "optional header magic 0x107",
            id="wrong-magic",
        ),
        pytest.param(
            _pe()[:0x3C] + struct.pack("<I", 0xFFFF) + _pe()[0x40:],
            "no PE signature at offset 0xffff",
            id="e-lfanew-past-the-end",
        ),
    ],
)
def test_linker_version_rejects_a_file_that_is_not_pe(data, message):
    """Anything but a whole PE header raises ``ValueError`` saying what is
    wrong."""
    with pytest.raises(ValueError, match=message):
        check.linker_version(data)


@pytest.mark.parametrize(
    "version", [(14, 36, 1001, 0), (14, 22, 2002, 0), (65535, 1, 2, 65535)]
)
def test_file_version_reads_the_fixed_file_info(version):
    """``dwFileVersionMS`` and ``dwFileVersionLS``, split in four."""
    assert check.file_version(_pe((14, 36), version)) == version


def test_file_version_without_a_resource_raises():
    """No key followed by the signature: ``ValueError``."""
    with pytest.raises(ValueError, match="no version resource"):
        check.file_version(_pe((14, 36), prefix=KEY + bytes(64)))

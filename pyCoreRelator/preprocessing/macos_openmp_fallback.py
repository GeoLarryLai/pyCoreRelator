"""
macOS OpenMP (Open Multi-Processing) runtime fallback for XGBoost and LightGBM.

The macOS wheels of XGBoost and LightGBM link to "@rpath/libomp.dylib" but do not ship it, so a plain
"pip install" fails on a Mac that has no Homebrew or conda libomp. scikit-learn's macOS wheels do ship
one (sklearn/.dylibs/libomp.dylib), but its install name is not "@rpath/libomp.dylib", so the macOS
dynamic loader (dyld) will not reuse it. This module makes a small private copy of that file whose install
name is "@rpath/libomp.dylib", ad-hoc signs it, and loads it into the process before XGBoost or
LightGBM is imported. It is used only when the normal import has already failed, so a system libomp
(Homebrew, conda, MacPorts) is always preferred and nothing is changed for users who have one.
It is skipped on Intel Macs, where scikit-learn's libomp is too old for the current XGBoost wheel,
so Intel Mac users install OpenMP themselves.

Included Functions:
- import_with_macos_openmp_fallback: Import xgboost or lightgbm, falling back to scikit-learn's bundled libomp on macOS
"""

import ctypes
import hashlib
import importlib
import os
import platform
import struct
import subprocess
import sys
import tempfile

_MACHO_MAGIC_64 = 0xFEEDFACF
_LC_ID_DYLIB = 0xD
_NEW_INSTALL_NAME = b"@rpath/libomp.dylib"
_loaded_copy = None


def _sklearn_libomp_path():
    """Return the libomp.dylib bundled in the scikit-learn wheel, or None if there is none."""
    try:
        import sklearn
    except Exception:
        return None
    path = os.path.join(os.path.dirname(sklearn.__file__), ".dylibs", "libomp.dylib")
    return path if os.path.isfile(path) else None


def _with_install_name_rpath_libomp(data):
    """Return the Mach-O bytes with the LC_ID_DYLIB install name set to @rpath/libomp.dylib (thin 64-bit files only)."""
    if len(data) < 32 or struct.unpack_from("<I", data, 0)[0] != _MACHO_MAGIC_64:
        return None
    ncmds = struct.unpack_from("<I", data, 16)[0]
    offset = 32
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<II", data, offset)
        if cmd == _LC_ID_DYLIB:
            name_offset = struct.unpack_from("<I", data, offset + 8)[0]
            start, end = offset + name_offset, offset + cmdsize
            if end - start < len(_NEW_INSTALL_NAME) + 1:
                return None
            patched = bytearray(data)
            patched[start:end] = _NEW_INSTALL_NAME.ljust(end - start, b"\0")
            return bytes(patched)
        offset += cmdsize
    return None


def _cache_dirs():
    home_cache = os.path.join(os.path.expanduser("~"), "Library", "Caches", "pyCoreRelator")
    return [home_cache, os.path.join(tempfile.gettempdir(), "pyCoreRelator-cache")]


def _load_sklearn_libomp_as_rpath_libomp():
    """Load the re-labelled libomp copy (RTLD_GLOBAL) so dyld resolves @rpath/libomp.dylib to it. Returns True on success."""
    global _loaded_copy
    if _loaded_copy:
        return True
    source = _sklearn_libomp_path()
    if source is None:
        return False
    with open(source, "rb") as handle:
        original = handle.read()
    patched = _with_install_name_rpath_libomp(original)
    if patched is None:
        return False
    digest = hashlib.sha1(patched).hexdigest()[:12]
    for cache_dir in _cache_dirs():
        target_dir = os.path.join(cache_dir, "libomp-" + digest)
        target = os.path.join(target_dir, "libomp.dylib")
        try:
            if not os.path.isfile(target):
                os.makedirs(target_dir, exist_ok=True)
                partial = target + ".%d.tmp" % os.getpid()
                with open(partial, "wb") as handle:
                    handle.write(patched)
                signed = subprocess.run(["codesign", "--force", "-s", "-", partial],
                                        capture_output=True).returncode == 0
                if not signed and os.uname().machine == "arm64":
                    os.remove(partial)
                    continue
                os.replace(partial, target)
            ctypes.CDLL(target, mode=ctypes.RTLD_GLOBAL)
            _loaded_copy = target
            return True
        except Exception:
            continue
    return False


def _is_intel_mac():
    return sys.platform == "darwin" and platform.machine() == "x86_64"


def import_with_macos_openmp_fallback(module_name):
    """
    Import xgboost or lightgbm; on macOS, if the import fails because libomp is missing,
    load scikit-learn's bundled libomp under the name the library expects and import again.

    A system libomp (Homebrew, conda, MacPorts) is never replaced: the fallback runs only after
    the normal import has failed, so no second OpenMP runtime is loaded for users who already have one.
    """
    try:
        return importlib.import_module(module_name)
    except Exception as first_error:
        if sys.platform != "darwin" or _is_intel_mac() or "libomp" not in str(first_error):
            raise
        if not _load_sklearn_libomp_as_rpath_libomp():
            raise
        for name in [m for m in sys.modules if m == module_name or m.startswith(module_name + ".")]:
            del sys.modules[name]
        return importlib.import_module(module_name)

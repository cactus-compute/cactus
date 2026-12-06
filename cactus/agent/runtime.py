"""The shared Cactus engine and its C ABI."""
import ctypes
import json
import os
import re
import warnings
from functools import wraps
import threading

lock = threading.RLock()


def synchronized(function):
    @wraps(function)
    def call(*args, **kwargs):
        with lock:
            return function(*args, **kwargs)
    return call


def bind(lib):
    text, integer = ctypes.c_char_p, ctypes.c_int
    samples = ctypes.POINTER(ctypes.c_float)
    signatures = {
        "load": ([text, ctypes.c_uint64], integer),
        "models": ([], integer),
        "last_error": ([], text),
        "init": ([text, text, text], integer),
        "render": ([text, text, text, text, integer], integer),
        "complete": ([text, samples, integer, integer, text, integer], integer),
        "set_audio": ([text, text, integer], None),
        "set_threads": ([integer], None),
        "reset": ([], None),
        "embed": ([text, samples, integer, samples, integer], integer),
        "transcribe": ([samples, integer, text, text, integer, text, integer], integer),
        "stream_transcribe_process": ([samples, integer, text, text, text, integer], integer),
        "stream_transcribe_stop": ([text, integer], integer),
        "describe": ([text, integer, integer, text, text, text, text, integer], integer),
    }
    for name, (arguments, result) in signatures.items():
        try:
            function = getattr(lib, "cactus_" + name)
        except AttributeError as exc:
            raise RuntimeError("incompatible engine: Cactus 4 requires the cactus_* ABI") from exc
        function.argtypes, function.restype = arguments, result
    return lib


def _library_path(generation=3):
    from . import fetch
    fetch._engine(generation)
    override = os.environ.get("CACTUS_LIB_PATH")
    if override:
        return override
    local = os.path.join(os.path.dirname(os.path.dirname(__file__)), fetch.lib_name())
    if os.path.isfile(local):
        return local
    return fetch.fetch_library(dest_dir=fetch.engine_cache_dir())


def _base_weights_path(generation=3):
    from . import fetch
    return fetch.fetch_weights(generation)


_lib_handles = {}
_active = {}
_loaded_base = {}
_threads = 0


@synchronized
def set_threads(threads):
    global _threads
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 0:
        raise ValueError("threads must be a whole number, or 0 for the automatic count")
    _threads = threads
    if 3 in _lib_handles:
        _lib_handles[3].cactus_set_threads(threads)


def _load_base(lib, generation):
    if _loaded_base.get(generation):
        return
    path = _base_weights_path(generation)
    with open(path, "rb") as handle:
        data = handle.read()
    if lib.cactus_load(data, len(data)) < 0:
        raise RuntimeError(f"cactus_load failed for {path}")
    _loaded_base[generation] = path
    _active.pop(generation, None)


# ERROR_SYSTEM_INTEGRITY_POLICY_VIOLATION: LoadLibrary's error when Smart App
# Control or another App Control policy blocks a DLL (#181 reports 0xc0e90002).
_APPLICATION_CONTROL_BLOCKED = 4551


def load_library(path):
    """ctypes.CDLL, with an explanation when Windows App Control blocks the engine."""
    try:
        return ctypes.CDLL(path)
    except OSError as error:
        if getattr(error, "winerror", None) != _APPLICATION_CONTROL_BLOCKED:
            raise
        raise OSError(
            f"Windows blocked the Cactus engine at {path} ({error}). If Smart App Control is on "
            "(Windows Security > App & browser control), it blocks unsigned DLLs it has no "
            "reputation for (https://github.com/cactus-compute/cactus/issues/181): run Cactus "
            "under WSL2, or turn Smart App Control off (on some Windows versions it can't be "
            "turned back on without resetting Windows). If it is off, another App Control policy "
            "blocked the file (Windows in S mode, or one set by your organization)."
        ) from error


def _load_cdll(generation):
    """Load the engine, retrying with the other libc build if the first is wrong.

    A musl system that reports itself as glibc (or the reverse) otherwise fails
    at load with a missing symbol such as strtoll_l.
    """
    path = _library_path(generation)
    try:
        return load_library(path)
    except OSError as first:
        from . import fetch

        other = fetch.other_libc_tag()
        if other is None:
            raise
        try:
            alt = fetch.fetch_library(dest_dir=os.path.dirname(path) or ".",
                                      tag=other, generation=generation)
            handle = ctypes.CDLL(alt)
        except Exception:
            raise first from None
        warnings.warn(f"the {fetch._platform_tag()} engine did not load ({first}); "
                      f"using the {other} build instead", stacklevel=3)
        return handle


def _lib(generation=3):
    from . import fetch
    fetch._engine(generation)
    if 3 not in _lib_handles:
        _lib_handles[3] = bind(_load_cdll(3))
        _lib_handles[3].cactus_set_threads(_threads)
    return _lib_handles[3]


@synchronized
def render(system, tools_json, calls_json):
    lib = _lib(3)
    size = 1 << 16
    while True:
        buffer = ctypes.create_string_buffer(size)
        if lib.cactus_render(system.encode("utf-8"), tools_json.encode("utf-8"), calls_json.encode("utf-8"),
                             buffer, size) >= 0:
            return json.loads(buffer.value.decode("utf-8"))
        error = lib.cactus_last_error().decode("utf-8", "replace")
        needed = re.search(r"(\d+) bytes needed", error)
        if not needed:
            raise ValueError(error)
        size = int(needed.group(1))

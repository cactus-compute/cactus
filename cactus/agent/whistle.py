from __future__ import annotations

import ctypes
import json
import os
import struct
import threading

from .runtime import synchronized, lock

from .audio import SAMPLE_RATE, _options, _samples
LANGUAGES = ("en", "de", "fr", "es", "it", "nl", "pl")
OUTPUT_BYTES_PER_SECOND = 4096

_loaded = None
_streaming = False
_idle = threading.Condition(lock)


def _weights_path():
    from .runtime import _base_weights_path
    from . import fetch

    return os.environ.get("CACTUS_WHISTLE_WEIGHTS") or _base_weights_path(fetch.WHISTLE)


def _lib():
    from .runtime import _lib as runtime
    return runtime()


def languages(weights):
    """Read the advertised language tokens without loading the model weights."""
    try:
        with open(weights, "rb") as handle:
            tag, count, codebook = struct.unpack("<III", handle.read(12))
            if tag != 0x05E12A84:
                return LANGUAGES

            file_size = os.fstat(handle.fileno()).st_size
            records_start = 196 + codebook * 4
            records_end = records_start + count * 44
            if records_end > file_size:
                return LANGUAGES
            handle.seek(records_start)
            for _ in range(count):
                record = handle.read(44)
                if len(record) != 44:
                    return LANGUAGES
                if record[0] != 4:  # CACT tokenizer record type
                    continue
                offset, size = struct.unpack_from("<QQ", record, 20)
                if offset < records_end or size < 24 or offset + size > file_size:
                    return LANGUAGES
                handle.seek(offset)
                return _read_language_tokens(handle, offset + size)
    except (OSError, struct.error):
        pass
    return LANGUAGES


def _read_language_tokens(handle, end):
    header = handle.read(24)
    count = struct.unpack_from("<I", header)[0]
    found = []
    for _ in range(count):
        if handle.tell() + 7 > end:
            return LANGUAGES
        length = struct.unpack("<fBH", handle.read(7))[2]
        if handle.tell() + length > end:
            return LANGUAGES
        raw_piece = handle.read(length)
        if len(raw_piece) != length:
            return LANGUAGES
        piece = raw_piece.decode("utf-8", "replace")
        if piece.startswith("<|") and piece.endswith("|>"):
            found.append(piece[2:-2])
    return tuple(found) or LANGUAGES


class Whistle:
    """Speech-to-text in English, German, French, Spanish, Italian, Dutch and Polish.

    Audio is a WAV file path or 16 kHz mono float samples in [-1, 1], of any length.
    Calls share the Cactus runtime and are serialized across threads.
    """

    def __init__(self, weights=None, buffer_size=1 << 18):
        self.weights = os.fspath(weights) if weights is not None else _weights_path()
        self._buffer = ctypes.create_string_buffer(buffer_size)
        self._bind()

    @synchronized
    def _bind(self):
        global _loaded
        lib = _lib()
        if _loaded == self.weights:
            return lib
        if _streaming:
            raise RuntimeError("a Whistle stream is running on other weights; finish it before loading these")
        with open(self.weights, "rb") as handle:
            data = handle.read()
        if lib.cactus_load(data, len(data)) < 0:
            _loaded = None
            raise RuntimeError(lib.cactus_last_error().decode("utf-8", "replace"))
        _loaded = self.weights
        return lib

    def _result(self, code):
        if code < 0:
            raise RuntimeError(_lib().cactus_last_error().decode("utf-8", "replace"))
        return json.loads(self._buffer.value.decode("utf-8", "replace"))

    def _reserve(self, size):
        if size > len(self._buffer):
            self._buffer = ctypes.create_string_buffer(size)

    @synchronized
    def transcribe(self, audio, language=None, keywords=None, word_timestamps=False) -> dict:
        """Returns {"text", "language", "ttft_ms", "decode_tps"}, plus "words" with start, end and probability when word_timestamps is set.

        language is one of LANGUAGES, or None to detect it. keywords are words or phrases for keyword biasing.
        """
        lib = self._bind()
        samples, count = _samples(audio)
        language, keywords = _options(language, keywords)
        self._reserve(count // SAMPLE_RATE * OUTPUT_BYTES_PER_SECOND)
        return self._result(lib.cactus_transcribe(samples, count, language, keywords, int(bool(word_timestamps)),
                                                  self._buffer, len(self._buffer)))

    def stream(self, chunks, language=None, keywords=None):
        """Live transcription: one dict per chunk, then one for the tail when the chunks end.

        chunks are 16 kHz mono float sample buffers, about a second each, with no limit on the total. Each dict has the
        "text" and "words" committed by that chunk, with times from the start of the stream, the unconfirmed "pending"
        tail, the "language", the seconds "received" and the "pass_ms" it took. Join the texts with a space.
        Other calls run between chunks and the chunks can be pulled from any thread. One stream runs at a time, a
        second one waits for it, and loading other weights while it runs raises.
        """
        global _streaming
        language, keywords = _options(language, keywords)
        with lock:
            _idle.wait_for(lambda: not _streaming)
            self._bind()
            _streaming = True
        try:
            for chunk in chunks:
                yield self._feed(chunk, language, keywords)
        finally:
            tail = self._stop()
        yield tail

    @synchronized
    def _feed(self, chunk, language, keywords):
        samples, count = _samples(chunk)
        self._reserve(count // SAMPLE_RATE * OUTPUT_BYTES_PER_SECOND)
        return self._result(_lib().cactus_stream_transcribe_process(samples, count, language, keywords, self._buffer,
                                                                    len(self._buffer)))

    @synchronized
    def _stop(self):
        global _streaming
        _streaming = False
        _idle.notify_all()
        return self._result(_lib().cactus_stream_transcribe_stop(self._buffer, len(self._buffer)))

    @synchronized
    def embed(self, audio) -> list[float]:
        """The encoder output, one row of floats per 80 ms frame, flattened."""
        lib = self._bind()
        samples, count = _samples(audio)
        size = lib.cactus_embed(None, samples, count, None, 0)
        if size < 0:
            raise RuntimeError(lib.cactus_last_error().decode("utf-8", "replace"))
        output = (ctypes.c_float * size)()
        if lib.cactus_embed(None, samples, count, output, size) != size:
            raise RuntimeError(lib.cactus_last_error().decode("utf-8", "replace"))
        return list(output)


_shared = {}


def _shared_model(weights):
    key = os.fspath(weights) if weights is not None else None
    if key not in _shared:
        _shared[key] = Whistle(weights=weights)
    return _shared[key]


def transcribe(audio, language=None, keywords=None, word_timestamps=False, weights=None) -> dict:
    """Speech to text, on the model this process already has loaded.

    audio is a WAV file path or 16 kHz mono float samples in [-1, 1], of any length.
    Returns {"text", "language", "ttft_ms", "decode_tps"}, plus "words" with start,
    end and probability when word_timestamps is set. language is one of LANGUAGES,
    or None to detect it; keywords are words or phrases for keyword biasing.
    """
    from .._telemetry import track

    track("transcribe", {"tuned": bool(weights), "timestamps": bool(word_timestamps)})
    return _shared_model(weights).transcribe(audio, language=language, keywords=keywords,
                                             word_timestamps=word_timestamps)


def stream(chunks, language=None, keywords=None, weights=None):
    """Live transcription on the model this process already has loaded: Whistle.stream with no limit on length.

    chunks are 16 kHz mono float sample buffers, about a second each. Yields one dict per chunk with the "text"
    and "words" committed by it, the unconfirmed "pending" tail, the "language", the seconds "received" and
    "pass_ms", then one for the tail when the chunks end.
    """
    from .._telemetry import track

    track("stream", {"tuned": bool(weights)})
    return _shared_model(weights).stream(chunks, language=language, keywords=keywords)

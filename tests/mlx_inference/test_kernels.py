import json

import mlx.core as mx
import numpy as np
import pytest

from cactus.mlx.checkpoint import RATE_BYTES, Checkpoint, books
from cactus.mlx.ops import CQLinear
from cactus.mlx.reference import decode_rows

BOOK_BITS = {'ffq16': (1, 2, 3, 3), 'ffq15': (2, 5, 5, 5), 'ffq2': (3, 8, 7, 7)}
SAFETENSORS_DTYPES = {np.dtype(np.int32): 'I32', np.dtype(np.uint8): 'U8', np.dtype(np.float32): 'F32'}


def fp8_near_one(rng, shape):
    return (rng.integers(5, 9, shape) << 3 | rng.integers(0, 8, shape)).astype(np.uint8)


def write_safetensors(path, tensors, leaves):
    header, blobs, offset = {}, [], 0
    for name, value in tensors.items():
        blob = np.ascontiguousarray(value).tobytes()
        blob += bytes(-len(blob) % 8)
        header[name] = {'dtype': SAFETENSORS_DTYPES[value.dtype], 'shape': list(value.shape),
                        'data_offsets': [offset, offset + value.nbytes]}
        blobs.append(blob)
        offset += len(blob)
    header['__metadata__'] = {'format': 'cq-consolidated-v1',
                              'cq.language_model': json.dumps({'leaves': leaves})}
    encoded = json.dumps(header).encode()
    encoded += b' ' * (-len(encoded) % 8)
    path.write_bytes(len(encoded).to_bytes(8, 'little') + encoded + b''.join(blobs))


def synthetic_checkpoint(path, integer, rows=40, width=256):
    rng = np.random.default_rng(7)
    tensors, leaves = {}, {}
    for book, (bs, bo, b1, b2) in BOOK_BITS.items():
        tensors[book + '.perm'] = np.stack([rng.permutation(16) for _ in range(1 << bs)]).astype(np.int32)
        tensors[book + '.pat'] = rng.integers(0, 4, (1 << bo, 8)).astype(np.int32)
        tensors[book + '.lo'] = rng.integers(0, 2, 1 << bo).astype(np.int32)
        for q, parity, bits in (('Q1', 'l1', b1), ('Q2', 'l2', b2)):
            tensors[book + '.' + q] = rng.integers(0, 8, (1 << bits, 4)).astype(np.int32)
            tensors[book + '.' + parity] = rng.integers(0, 2, 1 << bits).astype(np.int32)
        for levels in ('aoi', 'aei'):
            values = rng.integers(1, 30, 4) if integer else rng.uniform(0.5, 3, 4)
            tensors[book + '.' + levels] = values.astype(np.float32)
        tensors[book + '.KS'] = np.array([16], np.float32)
        tensors[book + '.beta'] = np.array([1.7], np.float32)
    for rate, size in RATE_BYTES.items():
        tensors[rate + '.codes'] = rng.integers(0, 256, (rows, width // 128 * size)).astype(np.uint8)
        tensors[rate + '.norms'] = fp8_near_one(rng, (rows, width // 128))
        tensors[rate + '.norm_scale'] = rng.uniform(0.5, 2, rows // 8).astype(np.float32)
        tensors[rate + '.a'] = fp8_near_one(rng, (width,))
        tensors[rate + '.c'] = fp8_near_one(rng, (rows,))
        leaves[rate] = {'rate': rate, 'shape': [rows, width], 'scale_rows': 8}
    write_safetensors(path, tensors, leaves)
    return Checkpoint(path)


@pytest.mark.parametrize('integer', [False, True], ids=['lut', 'integer'])
@pytest.mark.parametrize('rate', list(RATE_BYTES))
def test_matvec_and_gather_match_the_reference_decoder(tmp_path, integer, rate):
    cp = synthetic_checkpoint(tmp_path / 'model.safetensors', integer)
    try:
        book = books(cp)[rate]
        assert book.integer == integer
        op = CQLinear(cp, rate, book)
        weights = decode_rows(cp, rate, np.arange(op._n))
    finally:
        cp.close()
    x = np.random.default_rng(3).normal(size=(3, op._k)).astype(np.float32)
    expected = x @ weights.T
    np.testing.assert_allclose(np.array(op(mx.array(x))), expected, rtol=0, atol=2e-3 * np.abs(expected).max())
    np.testing.assert_allclose(np.array(op.gather(mx.arange(op._n), mx.float32)), weights, rtol=0, atol=1e-6 * np.abs(weights).max())

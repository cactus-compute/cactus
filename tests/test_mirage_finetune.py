import json
import struct
import types

import numpy as np
import pytest

from conftest import requires_engine

TINY = dict(dim=64, kv_heads=2, qk_dim=16, v_dim=16, dec_layers=2, lanes=2, sites=(1,), slots=64, hashes=1, canvas=64,
            stem=(8, 16, 32, 64), body_layers=1, hconv_kernel=5, attn_layers=1, attn_heads=2, attn_kv_heads=1,
            attn_qk_dim=8, attn_v_dim=16, registers=2, max_tokens=64, detections=8, regions=4, reads=2, dense_dim=16,
            reader_dim=32, reader_blocks=1)
CAT, DOG, CAT2, SIGN, LABEL = [100, 100, 300, 300], [500, 100, 700, 300], [100, 600, 300, 800], [400, 600, 600, 700], [0, 900, 200, 990]


def _show(lines):
    from cactus.model.mirage_finetune import DETECTION, REGION
    return [line.translate({c: f"<{'d' if c < REGION else 'r'}{c - (DETECTION if c < REGION else REGION)}>"
                            for c in range(DETECTION, REGION + 64)}) for line in lines]


def test_answers_become_the_decoder_lines_with_detection_and_text_slots():
    from cactus.model.mirage_finetune import render

    answer = {
        "scene": {"weather": "sunny", "time": "noon; late"},
        "objects": [{"id": 7, "name": "dog", "bbox": DOG, "score": 0.9, "position": "left", "description": {"color": "brown"},
                     "count": 1, "mask": [1, 2, 3]},
                    {"id": 3, "name": "cat", "bbox": CAT}, {"id": 3, "name": "cat", "bbox": CAT2},
                    {"id": 9, "name": "kite #2", "bbox": [900, 0, 990, 50]}],
        "regions": [{"id": 4, "name": "sky", "count": 2}],
        "text": [{"string": "STOP", "bbox": SIGN, "on": 7}, {"string": "hand written", "on": 4},
                 {"string": "lost", "bbox": [900, 900, 990, 990]}],
        "relations": [{"subject": 7, "predicate": "next to", "object": 3}, {"subject": 7, "predicate": "x", "object": 99}],
        "events": [{"actor": 3, "action": "runs", "target": 7}],
        "reasoning": "a cat and a dog",
    }
    lines, objects, texts = render(answer, [CAT, DOG, CAT2], [SIGN, LABEL])
    assert _show(lines) == [
        'S weather=sunny; time="noon; late"',
        "E1 cat *<d0><d2>",
        "E2 dog @left *<d1> {color=brown}",
        'E3 "kite #2"',
        "E4 sky #2",
        "T *<r0> ^2",
        'T "hand written" ^4',
        "T *<r1>",
        'R 2 "next to" 1',
        "V 1 runs >2",
    ]
    assert (objects, texts) == (1, 1)
    assert render({"objects": []}, [CAT], [SIGN]) == ([], 0, 0)


def test_lines_encode_refs_as_slot_tokens_after_the_reasoning():
    from cactus.model.mirage import MirageConfig
    from cactus.model.mirage_finetune import DETECTION, REGION, Tokens
    from cactus.model.tokenizer import THINK_END, THINK_START

    cfg = MirageConfig()
    tokens = Tokens(cfg)
    ids = tokens.encode("de", "a cat", ["E1 cat *" + chr(DETECTION + 2) + chr(DETECTION + 5), "T *" + chr(REGION + 1)])
    trace = tokens.sp.encode(THINK_START + "a cat" + THINK_END)
    assert ids[:2] == [cfg.bos, cfg.tag("de")] and ids[2:2 + len(trace)] == trace and ids[-1] == cfg.eos
    body = ids[2 + len(trace):-1]
    assert cfg.detection_base + 2 in body and body[body.index(cfg.detection_base + 2) + 1] == cfg.detection_base + 5
    assert body[-1] == cfg.region_base + 1
    assert tokens.sp.id_to_piece(body[0]) == "E" and tokens.blob[:4] == struct.pack("<I", 8192 + 11)


def test_resize_follows_the_engine():
    from cactus.model.mirage import resize

    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)
    assert resize(image, 60, 40, False) is image
    half = resize(image, 30, 20, True)
    assert np.array_equal(half, (image.astype(int).reshape(20, 2, 30, 2, 3).sum((1, 3)) + 2) >> 2)
    flat = np.full((37, 53, 3), 77, np.uint8)
    for width, height, area in ((40, 24, True), (90, 70, False), (60, 30, True)):
        out = resize(flat, width, height, area)
        assert out.shape == (height, width, 3) and (out == 77).all()


def test_letterbox_snaps_to_the_patch_and_pads_grey():
    from cactus.model.mirage import MirageConfig, letterbox

    pixels, extent = letterbox(np.zeros((480, 640, 3), np.uint8), MirageConfig())
    assert extent.tolist() == [384, 512] and (pixels[:384] == 0).all() and (pixels[384:] == 128).all()
    assert letterbox(np.zeros((500, 520, 3), np.uint8), MirageConfig())[1].tolist() == [512, 512]


def test_the_deploy_scheme_puts_embedding_and_mhc_at_4_bits():
    from cactus.model.mirage import DEPLOY_BITS
    from cactus.model.quantize import scheme_bits

    assert [scheme_bits(name, DEPLOY_BITS) for name in (
        "embedding", "embedding/embedding", "mhc_phi_res", "stack/mhc_phi_pre", "engram0.tables", "engrams_0/embedding",
        "stack/layers/block/cross_attn/q_proj/kernel", "layer03.q_proj", "reader.out")] == [4, 4, 4, 4, 2, 2, 2, 2, 2]
    assert scheme_bits("embedding", 4) == 4


def _rows(tmp_path, lines):
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def test_rows_name_the_bad_line(tmp_path):
    from PIL import Image
    from cactus.model.mirage_finetune import read_rows

    Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
    good = json.dumps({"image": "a.png", "answer": {"objects": []}})
    assert read_rows(_rows(tmp_path, [good, ""])) == [(str(tmp_path / "a.png"), {"objects": []}, "en")]
    for line, message in (("nope", "2: not JSON"), ('{"answer": {}}', '2: no "image"'),
                          ('{"image": "b.png", "answer": {}}', "b.png does not exist"),
                          ('{"image": "a.png", "answer": "a cat"}', '2: "answer" must be'),
                          ('{"image": "a.png", "answer": {}, "language": "xx"}', '2: "language" must be one of en')):
        with pytest.raises(SystemExit, match=message):
            read_rows(_rows(tmp_path, [good, line]))


def test_cli_wires_mirage_finetune_and_build():
    from cactus.cli.parser import parser

    args = parser().parse_args(["mirage", "finetune", "a.jsonl", "b.jsonl", "c.jsonl", "--epochs", "2"])
    assert (args.verb, args.train, args.test, args.epochs, args.lr, args.lora_rank, args.out) == (
        "finetune", "a.jsonl", "c.jsonl", 2, 3e-4, 16, None)
    args = parser().parse_args(["mirage", "build", "--lora", "x.safetensors"])
    assert (args.verb, args.lora, args.out) == ("build", "x.safetensors", None)
    assert parser().parse_args(["mirage", "describe", "a.png"]).verb == "describe"


def test_build_copies_the_published_archive_and_refuses_other_adapters(tmp_path, monkeypatch):
    from cactus.agent import fetch
    from cactus.model.checkpoints import write_adapter
    from cactus.model.mirage_finetune import build_main

    published = tmp_path / "mirage.cact"
    published.write_bytes(b"published")
    monkeypatch.setattr(fetch, "fetch_weights", lambda generation=3, dest_dir=None, force=False: str(published))
    out = tmp_path / "copy.cact"
    build_main(types.SimpleNamespace(lora=None, out=str(out)))
    assert out.read_bytes() == b"published"
    other = str(tmp_path / "whistle.safetensors")
    write_adapter(other, {"lora": {"a": {"A": np.zeros((2, 1)), "B": np.zeros((1, 2))}}, "scale": 1.0, "languages": ["en"]})
    with pytest.raises(SystemExit, match="not a Mirage adapter"):
        build_main(types.SimpleNamespace(lora=other, out=str(out)))


@pytest.fixture(scope="module")
def tiny_mirage(tmp_path_factory):
    import jax
    import jax.numpy as jnp
    from cactus.model.checkpoints import write_checkpoint
    from cactus.model.mirage import Mirage, MirageConfig

    cfg = MirageConfig(**TINY, flash=False)
    params = jax.tree.map(np.asarray, Mirage(cfg).init(
        jax.random.PRNGKey(0), jnp.zeros((1, 64, 64, 3), jnp.uint8), jnp.full((1, 2), 64, jnp.int32),
        jnp.zeros((1, 4), jnp.int32))["params"])
    path = tmp_path_factory.mktemp("mirage") / "tiny.safetensors"
    write_checkpoint(str(path), {"params": params, "config": cfg.__dict__})
    return str(path)


def _bits(path):
    from cactus.model.export import _HDR_FMT, _REC_FMT, REC_SIZE
    raw = open(path, "rb").read()
    count, codebook = struct.unpack_from(_HDR_FMT, raw)[1:3]
    start = struct.calcsize(_HDR_FMT) + codebook * 4
    return [struct.unpack_from(_REC_FMT, raw, start + i * REC_SIZE)[-1] for i in range(count)]


@pytest.mark.slow
def test_the_archive_stores_what_training_sees(tiny_mirage, tmp_path):
    from cactus.model.export import read_export
    from cactus.model.mirage import DEPLOY_BITS, LANGUAGES
    from cactus.model.mirage_finetune import Tokens, build, load_base, stored

    params, cfg = load_base(tiny_mirage)
    out = str(tmp_path / "tiny.cact")
    build(params, cfg, Tokens(cfg), out)
    header, tensors = read_export(out)
    assert header["vocab_size"] == cfg.vocab == 8192 + len(LANGUAGES) + 12 and header["num_layers"] == 2
    manifest = next(t for t in tensors if getattr(t, "shape", None) == (36,))
    assert manifest[0] == 4721 and manifest[1] == 8192 and list(manifest[-5:]) == [1] * 5
    seen = stored(params, DEPLOY_BITS)
    assert np.allclose(tensors[0], seen["embedding"]["embedding"], atol=1e-6)
    assert np.allclose(tensors[2], seen["stack"]["layers"]["block"]["self_attn"]["q_proj"]["kernel"][0].T, atol=1e-6)
    assert np.array_equal(tensors[1], seen["stack"]["layers"]["block"]["ZCRMSNorm_0"]["scale"][0])
    bits = _bits(out)
    assert bits[0] == 4 and bits[2] == 2 and 4 in bits[3:] and set(bits) <= {0, 2, 4}
    assert seen["dense"]["out"]["kernel"].dtype == np.float32 and np.array_equal(seen["dense"]["out"]["kernel"], params["dense"]["out"]["kernel"])


@pytest.mark.slow
def test_finetune_trains_builds_and_scores_through_the_engine(tiny_mirage, tmp_path, monkeypatch, capsys):
    from PIL import Image
    from cactus.agent import fetch, mirage as agent
    from cactus.model.checkpoints import read_adapter
    from cactus.model.mirage_finetune import build_main, finetune_main

    answer = {"scene": {"style": "flat"}, "objects": [], "regions": [{"id": 1, "name": "square", "count": 1}],
              "text": [{"string": "hi"}], "relations": [], "events": [], "reasoning": None}
    calls = []

    class Engine:
        def __init__(self, weights=None):
            self.weights = weights

        def describe(self, image, language=None):
            calls.append((self.weights, language))
            return dict(answer, reasoning="a grey square")

    monkeypatch.setattr(agent, "Mirage", Engine)
    monkeypatch.setattr(fetch, "fetch_weights", lambda generation=3, dest_dir=None, force=False: "published.cact")
    files = {}
    for name, count in (("train", 4), ("validation", 2), ("test", 2)):
        rows = []
        for i in range(count):
            Image.new("RGB", (80, 48), (90 + 20 * i, 90, 90)).save(tmp_path / f"{name}{i}.png")
            rows.append(json.dumps({"image": f"{name}{i}.png", "answer": answer, "language": "fr"}))
        files[name] = str(tmp_path / f"{name}.jsonl")
        (tmp_path / f"{name}.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    adapter = str(tmp_path / "adapter.safetensors")
    finetune_main(types.SimpleNamespace(**files, checkpoint=tiny_mirage, epochs=2, batch_size=2, lr=1e-3, lora_rank=4,
                                        lora_alpha=8.0, seed=0, checkpoint_dir=str(tmp_path), out=adapter))
    printed = capsys.readouterr().out
    assert "4 train, 2 validation, 2 test images" in printed and "Mirage's own for 8 rows" in printed
    assert "epoch     2/2" in printed and "100.0% base  100.0% tuned" in printed
    assert calls.count(("published.cact", "fr")) == 10 and calls.count((str(tmp_path / "adapter.cact"), "fr")) == 2
    saved = read_adapter(adapter)
    assert saved["model"] == "mirage" and saved["base"] == tiny_mirage and len(saved["lora"]) == 10
    out = str(tmp_path / "rebuilt.cact")
    build_main(types.SimpleNamespace(lora=adapter, out=out))
    assert open(out, "rb").read() == open(tmp_path / "adapter.cact", "rb").read()


@requires_engine
@pytest.mark.slow
def test_the_engine_loads_an_exported_archive(tiny_mirage, tmp_path):
    from cactus.agent.mirage import Mirage as Engine
    from cactus.model.mirage_finetune import Tokens, build, load_base

    params, cfg = load_base(tiny_mirage)
    out = str(tmp_path / "tiny.cact")
    build(params, cfg, Tokens(cfg), out)
    result = Engine(weights=out).describe(np.zeros((48, 80, 3), np.uint8), max_tokens=4)
    assert set(result) >= {"scene", "objects", "regions", "text", "relations", "events", "reasoning"}

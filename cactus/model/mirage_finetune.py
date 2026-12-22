import json
import os
import re
from dataclasses import replace
from functools import partial

import numpy as np

from .checkpoints import is_safetensors, read_adapter, write_adapter
from .finetune import _training_rng, init_lora, lora_target_paths, merge_lora
from .mirage import DEPLOY_BITS, LANGUAGES, SCALE, Mirage, letterbox, load_mirage, see

DEFAULT_BASE = "checkpoints/mirage.safetensors"
FULL_PRECISION = ("stem/", "dense/", "slot_proj/")
FP32 = ("dense/out/", "dense/bias")
MATCH = 0.5
PROMPT = 2
DETECTION, REGION = 0xE400, 0xE600
REFS = re.compile(f"([{chr(DETECTION)}-{chr(REGION + 0x1FF)}]+)")
ENTITY_MARKS = (" #", " @", " [", " (", " *", " {")
OPENERS = ('"', "[", "{")


def stored(params, bits):
    import jax
    from .export import _cq_pack, _cq_unpack
    from .quantize import CQ_GROUP_SIZE, _is_quant_leaf, _reduces_second_last, leaf_name, scheme_bits

    def visit(path, leaf):
        name, a = leaf_name(path), np.asarray(leaf, np.float32)
        if name.startswith(FP32):
            return a
        if not _is_quant_leaf(path, a) or name.startswith(FULL_PRECISION):
            return a.astype(np.float16).astype(np.float32)
        b, swap = scheme_bits(name, bits), _reduces_second_last(path)
        w = np.swapaxes(a, -1, -2) if swap else a
        rows = w.reshape(-1, w.shape[-1])
        back = _cq_unpack(*_cq_pack(rows, b, CQ_GROUP_SIZE), *rows.shape, b, CQ_GROUP_SIZE).reshape(w.shape)
        return np.swapaxes(back, -1, -2) if swap else back

    return jax.tree_util.tree_map_with_path(visit, params)


def read_image(path, cfg):
    from PIL import Image
    from ..agent.mirage import upright_rgb
    with Image.open(path) as opened:
        return letterbox(np.asarray(upright_rgb(opened)), cfg)


def source_boxes(boxes, count, extent, cfg):
    scale = np.array([cfg.canvas / extent[1], cfg.canvas / extent[0]] * 2)
    return np.minimum(SCALE, np.asarray(boxes[:count], np.float64) * scale)


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


def match(wanted, found):
    pairs = sorted(((iou(w, f), i, k) for i, w in enumerate(wanted) for k, f in enumerate(found)), reverse=True)
    picked, used = {}, set()
    for overlap, i, k in pairs:
        if overlap >= MATCH and i not in picked and k not in used:
            picked[i] = k
            used.add(k)
    return picked


def _literal(text):
    try:
        value = json.loads(text)
    except ValueError:
        return False
    return not isinstance(value, str)


def _token(value, reserved=()):
    bare = (isinstance(value, str) and value and value == value.strip() and "\n" not in value
            and not value.startswith(OPENERS) and not any(mark in value for mark in reserved) and not _literal(value))
    return value if bare else json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _pairs(values, keys, ends):
    return "; ".join(f"{_token(k, keys)}={_token(v, ends)}" for k, v in values.items())


def render(answer, objects, regions):
    groups = {}
    for item in answer.get("objects") or []:
        groups.setdefault(item.get("id"), (item, []))[1].append(item.get("bbox"))
    boxes = [(key, box) for key, (_, found) in groups.items() for box in found if box]
    picked = match([box for _, box in boxes], objects)
    refs = {key: sorted(k for i, k in picked.items() if boxes[i][0] == key) for key in groups}
    entities = sorted(((key, item, refs[key]) for key, (item, _) in groups.items() if refs[key]), key=lambda e: e[2][0])
    entities += [(key, item, []) for key, (item, _) in groups.items() if not refs[key]]
    entities += [(item.get("id"), item, []) for item in answer.get("regions") or []]
    number = {}
    for n, (key, _, _) in enumerate(entities, 1):
        number.setdefault(key, n)
    lines = ["S " + _pairs(answer["scene"], ("=", ";"), ("; ",))] if answer.get("scene") else []
    for n, (_, item, found) in enumerate(entities, 1):
        line = f"E{n} " + _token(item.get("name", ""), ENTITY_MARKS)
        if not found and "count" in item:
            line += " #" + _token(item["count"], ENTITY_MARKS)
        if "position" in item:
            line += " @" + _token(item["position"], ENTITY_MARKS)
        if found:
            line += " *" + "".join(chr(DETECTION + k) for k in found)
        if item.get("description"):
            line += " {" + _pairs(item["description"], ("=", ";", "{", "}"), ("; ", "}")) + "}"
        lines.append(line)
    texts = answer.get("text") or []
    boxed = [(i, item["bbox"]) for i, item in enumerate(texts) if item.get("bbox")]
    slot = {boxed[i][0]: k for i, k in match([box for _, box in boxed], regions).items()}
    for i, item in enumerate(texts):
        if item.get("bbox") and i not in slot:
            continue
        line = f"T *{chr(REGION + slot[i])}" if i in slot else "T " + json.dumps(item.get("string", ""), ensure_ascii=False)
        lines.append(line + (f" ^{number[item['on']]}" if item.get("on") in number else ""))
    if "text" in answer:
        lines += [f"T *{chr(REGION + k)}" for k in range(len(regions)) if k not in slot.values()]
    for r in answer.get("relations") or []:
        if r.get("subject") in number and r.get("object") in number:
            lines.append(f"R {number[r['subject']]} {_token(r.get('predicate', ''), (' ',))} {number[r['object']]}")
    for v in answer.get("events") or []:
        if v.get("actor") in number:
            target = f" >{number[v['target']]}" if v.get("target") in number else ""
            lines.append(f"V {number[v['actor']]} " + _token(v.get("action", ""), (" >",)) + target)
    return lines, len(boxes) - len(picked), len(boxed) - len(slot)


class Tokens:
    def __init__(self, cfg):
        import sentencepiece as spm
        from sentencepiece import sentencepiece_model_pb2
        from .tokenizer import get_tokenizer

        self.cfg, self.sp = cfg, get_tokenizer().sp
        proto = sentencepiece_model_pb2.ModelProto()
        proto.ParseFromString(self.sp.serialized_model_proto())
        proto.normalizer_spec.add_dummy_prefix = False
        self.middle = spm.SentencePieceProcessor(model_proto=proto.SerializeToString())

    def ref(self, char):
        value = ord(char)
        return self.cfg.detection_base + value - DETECTION if value < REGION else self.cfg.region_base + value - REGION

    def encode(self, language, trace, lines):
        from .tokenizer import THINK_END, THINK_START
        ids = [self.cfg.bos, self.cfg.tag(language), *self.sp.encode(THINK_START + trace + THINK_END)]
        body = len(ids)
        for part in REFS.split("\n".join(lines)):
            ids += [self.ref(c) for c in part] if REFS.fullmatch(part) else self.middle.encode(part) if part else []
        return ids + [self.cfg.eos], body


def read_rows(path):
    root = os.path.dirname(os.path.abspath(path))
    rows = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise SystemExit(f"{path}:{number}: not JSON ({error})") from None
            if not isinstance(row, dict) or not row.get("image"):
                raise SystemExit(f"{path}:{number}: no \"image\" path")
            image = os.path.join(root, row["image"])
            if not os.path.isfile(image):
                raise SystemExit(f"{path}:{number}: {image} does not exist")
            if not isinstance(row.get("answer"), dict):
                raise SystemExit(f"{path}:{number}: \"answer\" must be the JSON object Mirage.describe returns")
            language = row.get("language") or "en"
            if language not in LANGUAGES:
                raise SystemExit(f"{path}:{number}: \"language\" must be one of {' '.join(LANGUAGES)}")
            rows.append((image, row["answer"], language))
    return rows


def load_base(path):
    if not os.path.exists(path):
        from ..agent import fetch
        print(f"  {'fetch':<9} {path}  downloading from Hugging Face", flush=True)
        path = fetch.fetch_checkpoint(os.path.basename(path), os.path.dirname(path) or fetch.CHECKPOINT_PREFIX,
                                      generation=fetch.MIRAGE)
    params, cfg = load_mirage(path)
    if "dense" not in params or "slot_proj" not in params:
        raise SystemExit(f"{path} is not a Mirage checkpoint")
    return params, cfg


def prepare(rows, look, frozen, cfg, tokens, base):
    items, counts = [], np.zeros(3, np.int64)
    for image, answer, language in rows:
        pixels, extent = read_image(image, cfg)
        mem, mem_mask, found = look(frozen, pixels[None], extent[None])
        objects, regions = (list(source_boxes(np.asarray(boxes)[0], int(count[0]), extent, cfg)) for boxes, _, count in found)
        lines, *missed = render(answer, objects, regions)
        given = answer.get("reasoning")
        trace = given or base.describe(image, language=language).get("reasoning") or ""
        ids, body = tokens.encode(language, trace, lines)
        counts += [*missed, not given]
        items.append({"mem": np.asarray(mem[0]), "mem_mask": np.asarray(mem_mask[0]), "lines": lines, "ids": ids,
                      "start": PROMPT if given else body, "image": image, "language": language,
                      "objects": objects, "regions": regions})
    return items, counts


def _arrays(items, idx, length):
    tokens = np.zeros((len(idx), length), np.int32)
    for row, i in enumerate(idx):
        tokens[row, :len(items[i]["ids"])] = items[i]["ids"]
    return (np.stack([items[i]["mem"] for i in idx]), np.stack([items[i]["mem_mask"] for i in idx]), tokens,
            np.array([items[i]["start"] for i in idx], np.int32))


def loss_mask(tokens, start, pad):
    import jax.numpy as jnp
    targets = tokens[:, 1:]
    return targets, (targets != pad) & (jnp.arange(1, tokens.shape[1])[None] >= start[:, None])


def tuned(frozen, params, lora, scale):
    import jax.numpy as jnp
    from flax.traverse_util import flatten_dict, unflatten_dict
    from .quantize import cq_ste, scheme_bits

    merged, flat = flatten_dict(merge_lora(params, lora, scale)), dict(flatten_dict(frozen))
    for path in lora:
        bits = scheme_bits("/".join(path), DEPLOY_BITS)
        flat[path] = jnp.swapaxes(cq_ste(jnp.swapaxes(merged[path], -1, -2), bits), -1, -2)
    return unflatten_dict(flat)


def _key(line):
    return re.sub(r"^E\d+ ", "E ", line)


def score(archive, items):
    from collections import Counter
    from ..agent.mirage import Mirage as Engine
    engine = Engine(weights=archive)
    hit = wanted = made = 0
    for item in items:
        out = engine.describe(item["image"], language=item["language"])
        lines = render(out, item["objects"], item["regions"])[0]
        want, got = Counter(map(_key, item["lines"])), Counter(map(_key, lines))
        hit, wanted, made = hit + sum((want & got).values()), wanted + sum(want.values()), made + sum(got.values())
    return 2 * hit / max(wanted + made, 1)


def build(params, cfg, lora, scale, out):
    import shutil
    from ..agent import fetch
    from .export import _cross_tensors, _tensors, overwrite_tensors
    from .quantize import CQ_GROUP_SIZE

    changed = set()
    for path, adapter in lora.items():
        delta = np.asarray(adapter["A"]) @ np.asarray(adapter["B"])
        cross = "cross." if path[-3] == "cross_attn" else ""
        changed |= {f"layer{i:02d}.{cross}{path[-2]}" for i in range(len(delta)) if delta[i].any()}
    merged = merge_lora(params, lora, scale)
    head = _tensors(merged, cfg.cactus(), DEPLOY_BITS, CQ_GROUP_SIZE)
    manifest = len(head)
    placed = {**dict(enumerate(head)),
              **{manifest + 1 + k: t for k, t in enumerate(_cross_tensors(merged, cfg.dec_layers, DEPLOY_BITS, CQ_GROUP_SIZE))}}
    shutil.copyfile(fetch.fetch_weights(fetch.MIRAGE), out)
    overwrite_tensors(out, {i: t for i, t in placed.items() if t.name in changed})
    return len(changed)


def finetune_main(args):
    import jax
    import jax.numpy as jnp
    import optax
    from ..agent import fetch
    from ..agent.mirage import Mirage as Engine
    from .quantize import configure_deploy

    if args.epochs < 1 or args.batch_size < 1:
        raise SystemExit("--epochs and --batch-size must be at least 1")
    out = args.out or os.path.join(args.checkpoint_dir, "mirage_lora.safetensors")
    if not is_safetensors(out):
        raise SystemExit(f"--out must be a .safetensors file, got {out}")
    splits = [read_rows(path) for path in (args.train, args.validation, args.test)]
    for path, rows in zip((args.train, args.validation, args.test), splits):
        if not rows:
            raise SystemExit("no images in " + path)
    base_path = args.checkpoint or DEFAULT_BASE
    params, cfg = load_base(base_path)
    backend = jax.default_backend().lower()
    if backend == "metal":
        cfg = replace(cfg, flash=False, remat=False, scan_unroll=cfg.dec_layers)
    params = jax.device_put(jax.tree.map(lambda a: np.asarray(a, np.float32), params))
    frozen = jax.device_put(stored(params, DEPLOY_BITS))
    print(f"  {'backend':<9} {backend}  float32")

    configure_deploy(act_bits=8, kv_bits=8)
    tokens, base = Tokens(cfg), Engine(weights=fetch.fetch_weights(fetch.MIRAGE))
    look = jax.jit(partial(see, cfg))
    prepared = [prepare(rows, look, frozen, cfg, tokens, base) for rows in splits]
    objects, texts, traced = sum(counts for _, counts in prepared)
    long = sum(len(item["ids"]) > cfg.max_tokens + 1 for items, _ in prepared for item in items)
    items, validation, test = ([item for item in items if len(item["ids"]) <= cfg.max_tokens + 1] for items, _ in prepared)
    for path, kept in zip((args.train, args.validation, args.test), (items, validation, test)):
        if not kept:
            raise SystemExit(f"no image in {path} has an answer within {cfg.max_tokens} tokens")
    length = -(-max(len(item["ids"]) for split in (items, validation, test) for item in split) // 64) * 64
    print(f"  {'data':<9} {len(items)} train, {len(validation)} validation, {len(test)} test images"
          f"  {length} tokens per row" + (f"  {long} skipped (over {cfg.max_tokens} tokens)" if long else ""))
    if objects:
        print(f"  {'objects':<9} {objects} boxes match no detection and train as regions without a box")
    if texts:
        print(f"  {'text':<9} {texts} boxes match no text line slot and are left to the reader")
    if traced:
        print(f"  {'reasoning':<9} Mirage's own for {traced} rows without one, with no loss on it")

    model = Mirage(cfg)
    print(f"  {'numerics':<9} CQ embedding and mHC 4-bit, the rest 2-bit, STE + A8 (matches export)")
    paths = lora_target_paths(params)
    scale = args.lora_alpha / args.lora_rank
    seed = int(args.seed)
    rng = _training_rng(seed)
    lora = init_lora(params, paths, args.lora_rank, jax.random.PRNGKey(seed))
    print(f"  {'lora':<9} rank {args.lora_rank}  alpha {args.lora_alpha:g}  {len(paths)} weight groups")

    def loss_fn(lora, mem, mem_mask, ids, start):
        logits = model.apply({"params": tuned(frozen, params, lora, scale)}, ids[:, :-1], mem, mem_mask, True,
                             method=Mirage.logits)
        targets, mask = loss_mask(ids, start, cfg.pad)
        ce = optax.softmax_cross_entropy_with_integer_labels(logits, targets)
        return (ce * mask).sum() / jnp.maximum(mask.sum(), 1.0)

    batch, count = args.batch_size, len(items)
    total_steps = args.epochs * -(-count // batch)
    warmup = min(max(1, total_steps // 20), total_steps - 1)
    schedule = optax.warmup_cosine_decay_schedule(init_value=0.0, peak_value=args.lr, warmup_steps=warmup,
                                                  decay_steps=total_steps)
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule))
    opt_state = optimizer.init(lora)
    print(f"  {'schedule':<9} {total_steps} steps  warmup {warmup}  cosine decay  clip 1.0  (compiling...)")

    @jax.jit
    def train_step(lora, opt_state, mem, mem_mask, ids, start):
        loss, grads = jax.value_and_grad(loss_fn)(lora, mem, mem_mask, ids, start)
        updates, opt_state = optimizer.update(grads, opt_state, lora)
        return optax.apply_updates(lora, updates), opt_state, loss

    eval_step = jax.jit(loss_fn)
    every = max(1, total_steps // 50)
    step_i = 0
    for epoch in range(args.epochs):
        order = rng.permutation(count)
        last = 0.0
        for start in range(0, count, batch):
            lora, opt_state, loss = train_step(lora, opt_state, *_arrays(items, order[start:start + batch], length))
            last = float(loss)
            step_i += 1
            if step_i % every == 0:
                print(f"  {'step':<9} {step_i}/{total_steps}  loss {last:.4f}", flush=True)
        val = np.mean([float(eval_step(lora, *_arrays(validation, range(i, min(i + batch, len(validation))), length)))
                       for i in range(0, len(validation), batch)])
        print(f"  {'epoch':<9} {epoch + 1}/{args.epochs}  loss {last:.4f}  val {val:.4f}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    write_adapter(out, {
        "lora": {"/".join(p): {"A": np.asarray(v["A"]), "B": np.asarray(v["B"])} for p, v in lora.items()},
        "scale": float(scale),
        "base": base_path,
        "rank": args.lora_rank,
        "seed": seed,
        "model": "mirage",
    })
    print(f"  {'adapter':<9} {out}")
    archive = os.path.splitext(out)[0] + ".cact"
    build(params, cfg, lora, scale, archive)
    print(f"  {'lines':<9} {score(base.weights, test):.1%} base  {score(archive, test):.1%} tuned  "
          f"F1 of the expected lines on {len(test)} test images, read through the engine")
    print(f"  {'next':<9} cactus.Mirage(weights={archive!r}).describe('photo.png')")


def build_main(args):
    import shutil
    import jax.numpy as jnp
    from ..agent import fetch

    out = args.out or "mirage.cact"
    if not args.lora:
        shutil.copyfile(fetch.fetch_weights(fetch.MIRAGE), out)
        print(f"  {'wrote':<9} {out}  {os.path.getsize(out) / 1e6:.2f} MB  the published base archive")
        return
    adapter = read_adapter(args.lora)
    if adapter.get("model") != "mirage":
        raise SystemExit(f"{args.lora} is not a Mirage adapter")
    base = adapter.get("base") or DEFAULT_BASE
    params, cfg = load_base(base if os.path.exists(base) else os.path.join(fetch.CHECKPOINT_PREFIX, os.path.basename(base)))
    lora = {tuple(key.split("/")): {"A": jnp.asarray(v["A"]), "B": jnp.asarray(v["B"])} for key, v in adapter["lora"].items()}
    changed = build(params, cfg, lora, adapter["scale"], out)
    print(f"  {'merged':<9} {len(lora)} weight groups  {args.lora}")
    print(f"  {'wrote':<9} {out}  {os.path.getsize(out) / 1e6:.2f} MB  the published archive with {changed} tensors tuned")
    print(f"  {'next':<9} cactus.Mirage(weights={out!r}).describe('photo.png')")

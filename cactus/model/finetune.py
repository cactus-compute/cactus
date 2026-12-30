import functools
import json
import os
import sys

from .checkpoints import write_adapter
from .generate import augment_jsonl


if sys.platform == "darwin":
    os.environ.setdefault("ENABLE_PJRT_COMPATIBILITY", "1")

import numpy as np

from .tokenizer import (
    get_tokenizer, encode_pieces, BOS_ID, EOS_ID, PAD_ID,
    IM_START, IM_END, THINK_START, THINK_END,
    TOOLS_START, TOOLS_END, TOOL_CALL_START, TOOL_CALL_END,
)

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "gate_proj", "out_proj")


def _training_rng(seed):
    return np.random.default_rng(int(seed))


DEFAULT_BASE = "checkpoints/needle3.safetensors"


@functools.lru_cache(maxsize=4096)
def _render(system, tools_json, answers_json):
    from ..agent import runtime
    return runtime.render(system, tools_json, answers_json)


def render_example(example):
    tools = example.get("tools", [])
    tools_json = tools if isinstance(tools, str) else json.dumps(tools, separators=(",", ":"), ensure_ascii=False)
    answers = example.get("answers", example.get("function_calls", []))
    answers_json = answers if isinstance(answers, str) else json.dumps(answers, separators=(",", ":"), ensure_ascii=False)
    rendered = _render((example.get("system") or "").strip(), tools_json, answers_json)
    head = IM_START + "system\n" + rendered["system"] + IM_END + "\n" if rendered["system"] else ""
    head += IM_START + "user"
    if rendered["tools"]:
        head += "\n" + TOOLS_START + rendered["tools"] + TOOLS_END
    turn = "\n" + example["query"] + IM_END + "\n" + IM_START + "assistant\n"
    reasoning = (example.get("reasoning") or "").strip()
    think = THINK_START + "\n" + reasoning + "\n" + THINK_END + "\n" if reasoning else ""
    target = think + TOOL_CALL_START + rendered["calls"] + TOOL_CALL_END + IM_END
    return (head, turn), target, rendered["valid"]


def _encode(tokenizer, example):
    pieces, target, _ = render_example(example)
    prompt_ids = encode_pieces(tokenizer, pieces)
    target_ids = tokenizer.encode(target)
    ids = [BOS_ID] + prompt_ids + target_ids + [EOS_ID]
    mask = [0.0] * (1 + len(prompt_ids)) + [1.0] * (len(target_ids) + 1)
    return ids, mask


def from_chat(example):
    """A platform chat-format line (`messages` + OpenAI-form `tools`) as a local example.

    Handles one user turn answered by one assistant turn, with an optional system
    turn in front; returns None for anything else.
    """
    messages = example.get("messages")
    if not isinstance(messages, list) or "query" in example:
        return None
    turns = [m for m in messages if m.get("role") != "system"]
    if len(turns) != 2 or turns[0].get("role") != "user" or turns[1].get("role") != "assistant":
        return None
    answers = []
    for call in turns[1].get("tool_calls") or []:
        function = call.get("function") or call
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            arguments = json.loads(arguments) if arguments.strip() else {}
        answers.append({"name": function.get("name"), "arguments": arguments})
    tools = [t.get("function", t) if isinstance(t, dict) else t for t in example.get("tools") or []]
    out = {"query": turns[0].get("content") or "", "tools": tools, "answers": answers}
    system = [m.get("content") for m in messages if m.get("role") == "system"]
    if system and system[0]:
        out["system"] = system[0]
    return out


def read_examples(path, report=False):
    skipped = invalid = 0
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                example = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: not a JSON object ({exc.msg})") from None
            if not isinstance(example, dict):
                raise ValueError(f"{path}:{number}: not a JSON object")
            try:
                if "query" not in example:
                    example = from_chat(example)
                valid = example is not None and render_example(example)[2]
            except (ValueError, TypeError, AttributeError, KeyError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from None
            if example is None:
                skipped += 1
                continue
            if not valid:
                invalid += 1
                continue
            yield example
    if skipped and report:
        print(f"  skipped {skipped} line(s) that are neither query/answers nor single-turn chat format")
    if invalid and report:
        print(f"  skipped {invalid} example(s) whose answers do not match their tools' schemas")


def fit_max_len(path, tokenizer, cap):
    longest = 0
    for example in read_examples(path):
        longest = max(longest, len(_encode(tokenizer, example)[0]))
    bucket = 128
    while bucket < min(longest, cap):
        bucket *= 2
    return min(bucket, cap)


def load_jsonl(path, tokenizer, max_len):
    seqs, masks, kept, long = [], [], [], 0
    for example in read_examples(path, report=True):
        ids, mask = _encode(tokenizer, example)
        if len(ids) > max_len:
            long += 1
            continue
        pad = max_len - len(ids)
        seqs.append(ids + [PAD_ID] * pad)
        masks.append(mask + [0.0] * pad)
        kept.append(example)
    if long:
        print(f"  skipped {long} example(s) longer than {max_len} tokens")
    return np.array(seqs, np.int32), np.array(masks, np.float32), kept


def rung(params, config, layers):
    from .config import ladder_config, ladder_slice

    fields = dict(config.__dict__)
    fields.update(ladder_depths=(), ladder_sample=False, ladder_widths=())
    config = type(config)(**fields)
    if not layers or layers == config.num_layers:
        return params, config
    if not 2 <= layers < config.num_layers:
        raise ValueError(f"--layers must be in [2, {config.num_layers}], got {layers}")
    return ladder_slice(params, config, layers), ladder_config(config, layers)


def lora_target_paths(params):
    import jax.numpy as jnp
    from flax.traverse_util import flatten_dict
    flat = flatten_dict(params)
    paths = [path for path in flat
             if path[-1] == "kernel"
             and "layers" in path
             and any(t in path for t in LORA_TARGETS)]
    paths = [p for p in paths if jnp.max(jnp.abs(flat[p])) > 1e-6]
    return paths


def init_lora(params, paths, rank, key):
    import jax
    import jax.numpy as jnp
    from flax.traverse_util import flatten_dict
    flat = flatten_dict(params)
    lora = {}
    for path in paths:
        weight = flat[path]
        in_dim, out_dim = weight.shape[-2], weight.shape[-1]
        lead = weight.shape[:-2]
        key, sub = jax.random.split(key)
        lora[path] = {
            "A": jax.random.normal(sub, lead + (in_dim, rank), jnp.float32) / rank,
            "B": jnp.zeros(lead + (rank, out_dim), jnp.float32),
        }
    return lora


def merge_lora(params, lora, scale):
    import jax.numpy as jnp
    from flax.traverse_util import flatten_dict, unflatten_dict
    flat = dict(flatten_dict(params))
    for path, adapter in lora.items():
        flat[path] = flat[path] + (scale * jnp.matmul(adapter["A"], adapter["B"])).astype(flat[path].dtype)
    return unflatten_dict(flat)


def _calls_of(text):
    """Return [] for no call, or None for a malformed prediction."""
    if TOOL_CALL_START not in text:
        return []
    body, end, trailing = text.split(TOOL_CALL_START, 1)[1].partition(TOOL_CALL_END)
    if not end or TOOL_CALL_START in trailing:
        return None
    try:
        calls = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(calls, list):
        return None
    # Dropping even one invalid entry can turn a failed prediction into
    # an exact match, including the empty list for a refusal.
    result = []
    for call in calls:
        if not isinstance(call, dict):
            return None
        name = call.get("name")
        arguments = call.get("arguments", {})
        if not isinstance(name, str) or not name or not isinstance(arguments, dict):
            return None
        result.append((name, _value(arguments)))
    return result


def _value(value):
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return ("number", value)
    if isinstance(value, list):
        return ("array", tuple(_value(item) for item in value))
    return ("object", tuple(sorted((key, _value(item)) for key, item in value.items())))


def _score_quantised(model, params, lora, scale, tokenizer, held):
    """Exact-call accuracy of the held-out split under the export's numerics.

    The float model is not what ships: `cactus build` writes CQ W4 weights, so a
    fine-tune is scored through the same quantisation the archive uses, and the
    answer starts inside the reasoning block, as the engine starts it.
    """
    from .run import generate
    from .quantize import cq_ste_params, WEIGHT_BITS

    merged = cq_ste_params(merge_lora(params, lora, scale), WEIGHT_BITS)
    correct = 0
    for example in held:
        (head, turn), target, _ = render_example(example)
        text = generate(model, merged, tokenizer, (head, turn + THINK_START + "\n"), max_new_tokens=96,
                        temperature=0.0, stream=False)
        predicted = _calls_of(text)
        correct += predicted is not None and predicted == _calls_of(target)
    return correct, len(held)


def finetune_local(args, progress=None):
    import jax
    import jax.numpy as jnp
    import optax
    from .run import load_checkpoint
    from .architecture import SimpleAttentionNetwork
    from .quantize import configure_deploy, cq_ste_params, WEIGHT_BITS

    def emit(msg):
        print(msg, flush=True)
        if progress:
            progress(msg)

    base_path = args.checkpoint or DEFAULT_BASE
    data_path = args.jsonl_path
    if getattr(args, "generate", 0):
        data_path = augment_jsonl(data_path, args.generate, model=getattr(args, "model", None),
                                  workers=getattr(args, "workers", 8))

    params, config = load_checkpoint(base_path)
    config.dtype = "float32"
    params = jax.tree.map(lambda a: np.asarray(a).astype(np.float32), params)
    backend = jax.default_backend().lower()
    if backend == "metal":
        config.flash = False
        config.remat = False
        config.scan_unroll = config.num_layers
    params = jax.device_put(params)
    emit(f"  {'backend':<9} {backend}  float32")
    emit(f"  {'depth':<9} {config.num_layers} layers")
    tokenizer = get_tokenizer(config.vocab_size)
    max_len = fit_max_len(data_path, tokenizer, args.max_len)
    seqs, masks, examples = load_jsonl(data_path, tokenizer, max_len)
    if len(seqs) == 0:
        raise SystemExit(f"no usable examples in {data_path} fit in --max-len {args.max_len} tokens")
    emit(f"  {'data':<9} {len(seqs)} examples  seq_len {max_len}  cap {args.max_len}")

    model = SimpleAttentionNetwork(config)
    configure_deploy(act_bits=getattr(config, "act_bits", 8),
                     kv_bits=getattr(config, "kv_bits", 8))
    emit(f"  {'numerics':<9} CQ W{WEIGHT_BITS} STE + A8 (matches export)")
    paths = lora_target_paths(params)
    scale = args.lora_alpha / args.lora_rank
    seed = int(getattr(args, "seed", 0))
    rng = _training_rng(seed)
    lora = init_lora(params, paths, args.lora_rank, jax.random.PRNGKey(seed))
    emit(f"  {'lora':<9} rank {args.lora_rank}  alpha {args.lora_alpha:g}  {len(paths)} weight groups")

    n_val = min(int(len(seqs) * getattr(args, "val_split", 0.1)), len(seqs) - 1)
    val_examples = []
    if n_val > 0:
        order = rng.permutation(len(seqs))
        seqs, masks = seqs[order], masks[order]
        val_seqs, val_masks = seqs[:n_val], masks[:n_val]
        val_examples = [examples[i] for i in order[:n_val]]
        seqs, masks = seqs[n_val:], masks[n_val:]
        emit(f"  {'holdout':<9} {n_val} examples for validation")

    batch, count = args.batch_size, len(seqs)
    steps_per_epoch = -(-count // batch)
    total_steps = args.epochs * steps_per_epoch
    warmup = min(max(1, total_steps // 20), total_steps - 1)
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0, peak_value=args.lr,
        warmup_steps=warmup, decay_steps=total_steps)
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule))
    opt_state = optimizer.init(lora)
    emit(f"  {'schedule':<9} {total_steps} steps  warmup {warmup}  cosine decay  clip 1.0  (compiling...)")

    def loss_fn(lora, ids, mask):
        merged = cq_ste_params(merge_lora(params, lora, scale), WEIGHT_BITS)
        logits = model.apply({"params": merged}, ids, quant=True)
        logits, targets, mask = logits[:, :-1], ids[:, 1:], mask[:, 1:]
        ce = optax.softmax_cross_entropy_with_integer_labels(logits, targets)
        return (ce * mask).sum() / jnp.maximum(mask.sum(), 1.0)

    @jax.jit
    def train_step(lora, opt_state, ids, mask):
        loss, grads = jax.value_and_grad(loss_fn)(lora, ids, mask)
        updates, opt_state = optimizer.update(grads, opt_state, lora)
        return optax.apply_updates(lora, updates), opt_state, loss

    eval_step = jax.jit(loss_fn)

    every = max(1, total_steps // 50)
    step_i = 0
    for epoch in range(args.epochs):
        order = rng.permutation(count)
        last = 0.0
        for start in range(0, count, batch):
            idx = order[start:start + batch]
            lora, opt_state, loss = train_step(lora, opt_state,
                                               jnp.asarray(seqs[idx]), jnp.asarray(masks[idx]))
            last = float(loss)
            step_i += 1
            if step_i % every == 0:
                emit(f"  {'step':<9} {step_i}/{total_steps}  loss {last:.4f}")
        if n_val > 0:
            val = np.mean([float(eval_step(lora, jnp.asarray(val_seqs[i:i + batch]),
                                           jnp.asarray(val_masks[i:i + batch])))
                           for i in range(0, n_val, batch)])
            emit(f"  {'epoch':<9} {epoch + 1}/{args.epochs}  loss {last:.4f}  val {val:.4f}")
        else:
            emit(f"  {'epoch':<9} {epoch + 1}/{args.epochs}  loss {last:.4f}")

    if val_examples and getattr(args, "score", True):
        correct, total = _score_quantised(model, params, lora, scale, tokenizer, val_examples)
        emit(f"  {'accuracy':<9} {correct}/{total} held-out calls exact, scored on the "
             f"W{WEIGHT_BITS} weights the archive ships")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    out = args.out or os.path.join(args.checkpoint_dir, "needle_lora.safetensors")
    write_adapter(out, {
        "lora": {"/".join(p): {"A": np.asarray(v["A"]), "B": np.asarray(v["B"])}
                 for p, v in lora.items()},
        "scale": float(scale),
        "base": base_path,
        "rank": args.lora_rank,
        "seed": seed,
    })
    print(f"  {'adapter':<9} {out}")
    print(f"  {'next':<9} cactus build {base_path} --lora {out}")
    print(f"  {'note':<9} local tuning leaves the confidence head untrained; cactus build drops it and confidence reports None")

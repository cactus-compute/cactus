import json
import os
import types

import pytest

pytestmark = pytest.mark.slow

TOOLS = [{"name": "send_email", "parameters": {"type": "object", "properties": {
    "to": {"type": "string"}, "subject": {"type": "string"}}, "required": ["to"]}}]


def _write_data(path):
    rows = [
        {"tools": TOOLS, "query": "email a@b.com about lunch",
         "reasoning": "to from query", "answers": [
             {"name": "send_email", "arguments": {"to": "a@b.com", "subject": "lunch"}}]},
        {"tools": TOOLS, "query": "nothing actionable here",
         "reasoning": "off-topic", "answers": []},
    ]
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _finetune_args(data, checkpoint, out, ckpt_dir):
    return types.SimpleNamespace(
        jsonl_path=str(data), checkpoint=checkpoint, epochs=1, batch_size=2,
        lr=1e-3, lora_rank=4, lora_alpha=8.0, max_len=256, generate=0,
        model=None, checkpoint_dir=str(ckpt_dir), out=str(out))


def test_finetune_writes_adapter(tiny_checkpoint, tmp_path):
    from cactus.model.finetune import finetune_local

    data = tmp_path / "data.jsonl"
    _write_data(data)
    out = tmp_path / "adapter.safetensors"
    progress = []
    finetune_local(_finetune_args(data, tiny_checkpoint, out, tmp_path / "ck"),
                   progress=progress.append)

    assert any("loss" in m for m in progress)
    assert any("CQ W4 STE + A8" in m for m in progress)
    assert out.exists()
    from cactus.model.checkpoints import read_adapter
    adapter = read_adapter(str(out))
    assert adapter["rank"] == 4
    assert abs(adapter["scale"] - 2.0) < 1e-6
    assert adapter["base"] == tiny_checkpoint
    assert "qat_bits" not in adapter
    assert adapter["lora"]
    for value in adapter["lora"].values():
        assert "A" in value and "B" in value


def test_finetune_then_build_merges(tiny_checkpoint, tmp_path, published_base):
    from cactus.model.build import build_main
    from cactus.model.finetune import finetune_local
    from cactus.model.export import read_export

    data = tmp_path / "data.jsonl"
    _write_data(data)
    adapter = tmp_path / "adapter.safetensors"
    finetune_local(_finetune_args(data, tiny_checkpoint, adapter, tmp_path / "ck"))

    out = str(tmp_path / "merged.cact")
    build_main(types.SimpleNamespace(checkpoint=tiny_checkpoint, lora=str(adapter),
                                     out=out, upload=False))
    assert os.path.exists(out)
    header, _ = read_export(out)
    assert header["num_tensors"] > 0


def test_build_without_a_checkpoint_uses_the_adapter_base(tiny_checkpoint, tmp_path, published_base):
    from cactus.model.build import build_main
    from cactus.model.finetune import finetune_local
    from cactus.model.export import read_export

    data = tmp_path / "data.jsonl"
    _write_data(data)
    adapter = tmp_path / "adapter.safetensors"
    finetune_local(_finetune_args(data, tiny_checkpoint, adapter, tmp_path / "ck"))
    out = str(tmp_path / "from_adapter.cact")
    build_main(types.SimpleNamespace(checkpoint=None, lora=str(adapter), out=out,
                                     upload=False))
    header, _ = read_export(out)
    assert header["num_layers"] == 4


def test_finetune_rng_is_controlled_by_seed():
    from cactus.model.finetune import _training_rng

    a = _training_rng(17)
    b = _training_rng(17)
    c = _training_rng(18)
    a_orders = [a.permutation(12).tolist() for _ in range(3)]
    b_orders = [b.permutation(12).tolist() for _ in range(3)]
    c_orders = [c.permutation(12).tolist() for _ in range(3)]
    assert a_orders == b_orders
    assert a_orders != c_orders


def test_finetune_adapter_records_realized_seed(tiny_checkpoint, tmp_path):
    from cactus.model.finetune import finetune_local

    data = tmp_path / "data.jsonl"
    rows = []
    for i in range(4):
        rows.append({
            "tools": TOOLS,
            "query": f"email user{i}@example.com about item {i}",
            "answers": [{"name": "send_email", "arguments": {"to": f"user{i}@example.com", "subject": f"item {i}"}}],
        })
    with data.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    out = tmp_path / "seeded-adapter.safetensors"
    args = _finetune_args(data, tiny_checkpoint, out, tmp_path / "ck")
    args.seed = 17
    args.val_split = 0.0
    finetune_local(args)

    from cactus.model.checkpoints import read_adapter
    adapter = read_adapter(str(out))
    assert adapter["seed"] == 17


def test_finetune_adapter_defaults_to_safetensors_and_builds(tiny_checkpoint_safetensors, tmp_path, published_base):
    from cactus.model.build import build_main
    from cactus.model.finetune import finetune_local
    from cactus.model.checkpoints import read_adapter
    from cactus.model.export import read_export

    data = tmp_path / "data.jsonl"
    _write_data(data)
    args = _finetune_args(data, tiny_checkpoint_safetensors, "", tmp_path / "ck")
    args.out = None
    finetune_local(args)
    adapter_path = tmp_path / "ck" / "needle_lora.safetensors"
    assert adapter_path.exists()
    adapter = read_adapter(adapter_path)
    assert adapter["rank"] == 4 and abs(adapter["scale"] - 2.0) < 1e-6
    assert adapter["base"] == tiny_checkpoint_safetensors
    assert adapter["lora"] and all("A" in v and "B" in v for v in adapter["lora"].values())

    out = str(tmp_path / "merged_st.cact")
    build_main(types.SimpleNamespace(checkpoint=tiny_checkpoint_safetensors,
                                     lora=str(adapter_path), out=out, upload=False))
    header, _ = read_export(out)
    assert header["num_tensors"] > 0


def test_finetune_scores_the_kept_holdout_when_long_examples_are_skipped(tiny_checkpoint, tmp_path, monkeypatch):
    from cactus.model import finetune

    rows = [
        {
            "tools": TOOLS,
            "query": f"email user{i}@example.com about topic {i}",
            "answers": [{"name": "send_email", "arguments": {"to": f"user{i}@example.com", "subject": f"topic {i}"}}],
        }
        for i in range(10)
    ]
    overlong = {
        "tools": TOOLS,
        "query": "email long@example.com about " + ("very long detailed topic text " * 30),
        "answers": [{"name": "send_email", "arguments": {"to": "long@example.com", "subject": "long"}}],
    }
    data = tmp_path / "data.jsonl"
    with data.open("w", encoding="utf-8") as handle:
        for row in rows + [overlong]:
            handle.write(json.dumps(row) + "\n")

    # With seed 5, permutation(11)[0] == 10 (the skipped overlong row) while
    # permutation(10)[0] == 7 (the kept validation row).
    scored = []
    real_score = finetune._score_quantised

    def spy(model, params, lora, scale, tokenizer, held):
        scored.extend(held)
        return real_score(model, params, lora, scale, tokenizer, held)

    monkeypatch.setattr(finetune, "_score_quantised", spy)
    out = tmp_path / "adapter.safetensors"
    args = _finetune_args(data, tiny_checkpoint, out, tmp_path / "ck")
    args.max_len = 128
    args.batch_size = 9
    args.seed = 5
    args.val_split = 0.1
    finetune.finetune_local(args)

    assert out.exists()
    expected_idx = int(finetune._training_rng(5).permutation(len(rows))[0])
    assert [row["query"] for row in scored] == [rows[expected_idx]["query"]]

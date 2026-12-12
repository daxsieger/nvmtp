import json

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from nvmtp import formats
from nvmtp.checkpoint import Checkpoint
from nvmtp.cli import main
from nvmtp.targets import text_target

from . import synth

TOKENS = mx.array([[1, 5, 9, 200, 3, 77, 12, 4]])


def test_e2m1_e4m3_match_mlx_nvfp4():
    """La nostra decodifica NVFP4 coincide con quella nativa di MLX."""
    w = mx.random.normal((32, 128))
    wq, scales = mx.quantize(w, mode="nvfp4")[:2]
    ref = np.array(mx.dequantize(wq, scales, mode="nvfp4").astype(mx.float32))
    ours = formats.dequant_nvfp4(np.array(wq).view(np.uint8), np.array(scales), 1.0)
    np.testing.assert_array_equal(ours, ref)


def test_e4m3_lut():
    assert formats._E4M3[0x7E] == 448.0
    assert np.isnan(formats._E4M3[0x7F])
    assert formats._E4M3[0x38] == 1.0
    assert formats._E4M3[0x01] == 2.0 ** -9


def _f32(model):
    # MLX su CPU Linux: GatherMM solo in float32 (su Apple GPU non serve)
    model.set_dtype(mx.float32)
    return model


def _text_logits(model):
    return np.array(_f32(model)(TOKENS).astype(mx.float32))


def _ref_text_model(exact):
    model = text_target(dict(synth.CONFIG), 64).model
    w = {k: mx.array(v) for k, v in exact.items() if k.startswith(("backbone", "lm_head"))}
    model.load_weights(list(model.sanitize(w).items()))
    return model


def _rel(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


@pytest.mark.parametrize("vl", [False, True])
def test_inspect_and_dequant(tmp_path, vl, capsys):
    exact = synth.build(tmp_path / "src", vl=vl)
    ck = Checkpoint(tmp_path / "src")
    assert ck.is_vl == vl
    assert ck.lm_prefix == ("language_model." if vl else "")
    s = ck.summary()
    assert s["formats"]["nvfp4"] > 0 and s["formats"]["fp8"] > 0
    assert s["mtp_config"] == {"num_nextn_predict_layers": 1,
                               "mtp_hybrid_override_pattern": "*E"}
    assert ck.mtp_names() and all(n.startswith("mtp.") for n in ck.mtp_names())
    for n in ck.logical_names():
        np.testing.assert_array_equal(ck.load(n), exact[n], err_msg=n)
    main(["inspect", str(tmp_path / "src")])
    assert "mtp.layers.0.eh_proj.weight" in capsys.readouterr().out


@pytest.mark.parametrize("bits,tol", [(16, 0.01), (8, 0.05), (4, 0.4)])
def test_convert_text(tmp_path, bits, tol):
    from mlx_lm.utils import load_model

    exact = synth.build(tmp_path / "src")
    out = tmp_path / "out"
    main(["convert", str(tmp_path / "src"), "-o", str(out), "--bits", str(bits),
          "--shard-size-gb", "0.0001"])
    cfg = json.loads((out / "config.json").read_text())
    assert ("quantization" in cfg) == (bits < 16)
    assert len(list(out.glob("model-*.safetensors"))) > 1
    model, _ = load_model(out)
    assert _rel(_text_logits(model), _text_logits(_ref_text_model(exact))) < tol
    wm = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    # MTP incorporate nel checkpoint (dove le cerca oMLX), non in un sidecar
    assert "mtp.layers.0.eh_proj.weight" in wm
    assert "mtp.layers.1.mixer.switch_mlp.fc1.weight" in wm
    assert not any(".experts." in k for k in wm)
    assert all(f.startswith("model") for f in set(wm.values()))
    assert not list(out.glob("mtp*")) and not (tmp_path / "out-mtp").exists()


@pytest.mark.parametrize("bits,tol", [(16, 0.01), (4, 0.4)])
def test_convert_vlm(tmp_path, bits, tol):
    from mlx_vlm.utils import load_model

    exact = synth.build(tmp_path / "src", vl=True)
    out = tmp_path / "vl"
    main(["convert", str(tmp_path / "src"), "-o", str(out), "--bits", str(bits),
          "--mtp-mode", "drafter"])

    cfg = json.loads((out / "config.json").read_text())
    assert cfg["model_type"] == "nemotron_h_omni"
    assert cfg["vision_config"]["hidden_size"] == 64  # oMLX: VLM se vision_config non è vuoto
    assert cfg["text_config"]["hidden_size"] == 128
    assert "quantization_config" not in cfg or cfg["quantization_config"].get("mode") == "affine"
    assert (out / "preprocessor_config.json").exists()
    assert not (out / "hf_quant_config.json").exists()

    model = load_model(out)  # strict: tutti i parametri devono esserci
    params = dict(tree_flatten(model.parameters()))
    # encoder visivo intatto (bf16), non quantizzato
    k = "vision_model.radio_model.model.blocks.0.attn.qkv.weight"
    assert params[k].dtype == mx.bfloat16
    np.testing.assert_allclose(np.array(params[k].astype(mx.float32)), exact[k], atol=1e-2)
    # proiettore rinominato da mlp1.N a mlp1.layers.N come fa mlx-vlm
    assert "mlp1.layers.1.weight" in params
    if bits == 4:
        assert "language_model.backbone.layers.2.mixer.switch_mlp.fc1.scales" in params
        assert "mlp1.layers.1.scales" in params

    got = np.array(_f32(model.language_model)(TOKENS).logits.astype(mx.float32))
    assert _rel(got, _text_logits(_ref_text_model(exact))) < tol

    # drafter MTP in cartella separata, caricabile da mlx-vlm
    d = tmp_path / "vl-mtp"
    dcfg = json.loads((d / "config.json").read_text())
    assert dcfg["model_type"] == "nemotron_h_mtp"
    drafter = load_model(d)
    dp = dict(tree_flatten(drafter.parameters()))
    assert "layers.1.mixer.switch_mlp.fc1.weight" in dp
    assert "layers.0.eh_proj.weight" in dp


@pytest.mark.parametrize("bits", [4, 16])
def test_extract_mtp(tmp_path, bits):
    from mlx_vlm.utils import load_model

    exact = synth.build(tmp_path / "src", vl=True)
    out = tmp_path / "mtp"
    main(["extract-mtp", str(tmp_path / "src"), "-o", str(out), "--bits", str(bits)])
    w = mx.load(str(out / "model.safetensors"))
    assert not any(k.startswith(("backbone", "language_model", "mtp.")) for k in w)
    load_model(out)

    fc1 = "layers.1.mixer.switch_mlp.fc1"
    ref = np.stack([exact[f"mtp.layers.1.mixer.experts.{e}.up_proj.weight"] for e in range(4)])
    if bits == 4:
        deq = mx.dequantize(w[f"{fc1}.weight"], w[f"{fc1}.scales"], w[f"{fc1}.biases"])
        assert np.abs(np.array(deq.astype(mx.float32)) - ref).max() < 0.02
        eh = mx.dequantize(*(w[f"layers.0.eh_proj.{s}"] for s in ("weight", "scales", "biases")))
        assert np.abs(np.array(eh.astype(mx.float32))
                      - exact["mtp.layers.0.eh_proj.weight"]).max() < 0.02
        assert w["layers.0.enorm.weight"].dtype == mx.bfloat16
        assert w["layers.1.mixer.gate.weight"].dtype == mx.bfloat16
        assert json.loads((out / "config.json").read_text())["quantization"]["bits"] == 4
    else:
        assert not any(k.endswith(".scales") for k in w)
        np.testing.assert_allclose(np.array(w[f"{fc1}.weight"].astype(mx.float32)), ref,
                                   atol=1e-2)


def test_convert_cleans_previous_output(tmp_path):
    synth.build(tmp_path / "src", vl=True)
    out = tmp_path / "vl"
    out.mkdir()
    for f in ("mtp.safetensors", "mtp_config.json", "model-00009-of-00009.safetensors"):
        (out / f).write_bytes(b"x")
    main(["convert", str(tmp_path / "src"), "-o", str(out), "--no-mtp"])
    assert not (out / "mtp.safetensors").exists()
    assert not (out / "mtp_config.json").exists()
    assert not (out / "model-00009-of-00009.safetensors").exists()
    assert not (tmp_path / "vl-mtp").exists()


def test_convert_vlm_embedded_mtp(tmp_path):
    from mlx_vlm.utils import load_model

    synth.build(tmp_path / "src", vl=True)
    out = tmp_path / "vl"
    main(["convert", str(tmp_path / "src"), "-o", str(out)])
    wm = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert "language_model.mtp.layers.0.eh_proj.scales" in wm
    load_model(out)  # mlx-vlm scarta mtp.* al caricamento: il VLM si carica comunque


def _with_lightning_mtp_head(model, args):
    """Testa MTP con la struttura che il patch Nemotron-H di oMLX aggiunge al
    modello mlx-lm (omlx/patches/mlx_lm_mtp/nemotron_h_model.py): i percorsi dei
    parametri coincidono con i nomi su disco mtp.layers.{0,1}.*"""
    import mlx.nn as nn
    from mlx_lm.models import nemotron_h as nh

    H, eps = args.hidden_size, args.layer_norm_epsilon

    class L0(nn.Module):
        def __init__(self):
            super().__init__()
            self.eh_proj = nn.Linear(2 * H, H, bias=False)
            self.enorm = nn.RMSNorm(H, eps=eps)
            self.hnorm = nn.RMSNorm(H, eps=eps)
            self.norm = nn.RMSNorm(H, eps=eps)
            self.mixer = nh.NemotronHAttention(args)

    class L1(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.RMSNorm(H, eps=eps)
            self.mixer = nh.NemotronHMoE(args)
            self.final_layernorm = nn.RMSNorm(H, eps=eps)

    class MTP(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [L0(), L1()]

    model.mtp = MTP()
    return model


@pytest.mark.parametrize("bits,mtp_bits", [(16, 16), (4, 4), (4, 8)])
def test_embedded_mtp_matches_lightning_mtp_layout(tmp_path, bits, mtp_bits):
    """I pesi mtp.* si caricano in modo strict in una testa con la struttura di oMLX,
    con la stessa logica di quantizzazione di mlx_lm.load."""
    import mlx.nn as nn
    from mlx_lm.utils import _get_classes

    exact = synth.build(tmp_path / "src")
    out = tmp_path / "out"
    main(["convert", str(tmp_path / "src"), "-o", str(out), "--bits", str(bits),
          "--mtp-bits", str(mtp_bits)])
    cfg = json.loads((out / "config.json").read_text())
    weights = {}
    for f in out.glob("model*.safetensors"):
        weights.update(mx.load(str(f)))
    mtp_w = {k: v for k, v in weights.items() if k.startswith("mtp.")}

    model_cls, args_cls = _get_classes(cfg)
    args = args_cls.from_dict(cfg)
    model = _with_lightning_mtp_head(model_cls(args), args)
    q = cfg.get("quantization")
    if q:
        def pred(p, m):
            if p in q:
                return q[p]
            return hasattr(m, "to_quantized") and f"{p}.scales" in mtp_w

        nn.quantize(model.mtp, group_size=q["group_size"], bits=q["bits"],
                    class_predicate=lambda p, m: pred("mtp." + p, m))
    model.mtp.load_weights([(k[len("mtp."):], v) for k, v in mtp_w.items()], strict=True)

    if mtp_bits == 16:
        w = dict(tree_flatten(model.mtp.parameters()))["layers.0.eh_proj.weight"]
        np.testing.assert_allclose(np.array(w.astype(mx.float32)),
                                   exact["mtp.layers.0.eh_proj.weight"], atol=1e-2)
    else:
        assert model.mtp.layers[0].eh_proj.bits == mtp_bits
        assert model.mtp.layers[1].mixer.switch_mlp.fc1.bits == mtp_bits
    assert not hasattr(model.mtp.layers[1].mixer.gate, "scales")  # router non quantizzato


def _tokenizer_loads(path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(path))  # come mlx-lm / oMLX
    assert tok.is_fast and (path / "tokenizer.json").is_file()
    assert tok("t1 t2 t3")["input_ids"][-3:] == [1, 2, 3]


@pytest.mark.parametrize("tokenizer_dir", ["", "llm"])
def test_convert_produces_loadable_tokenizer(tmp_path, tokenizer_dir):
    synth.build(tmp_path / "src", vl=True, tokenizer_dir=tokenizer_dir)
    out = tmp_path / "txt"
    main(["convert", str(tmp_path / "src"), "-o", str(out), "--text-only"])
    _tokenizer_loads(out)


def test_fix_tokenizer_repairs_existing_conversion(tmp_path, capsys):
    synth.build(tmp_path / "src")
    out = tmp_path / "out"
    main(["convert", str(tmp_path / "src"), "-o", str(out)])
    (out / "tokenizer.json").unlink()  # come la cartella che dava errore in oMLX
    main(["fix-tokenizer", str(tmp_path / "src"), "-o", str(out)])
    _tokenizer_loads(out)


def test_missing_tokenizer_is_reported(tmp_path, capsys):
    synth.build(tmp_path / "src", tokenizer_dir=None)
    out = tmp_path / "out"
    main(["convert", str(tmp_path / "src"), "-o", str(out)])
    assert "tokenizer non è caricabile" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["fix-tokenizer", str(tmp_path / "src"), "-o", str(out)])


def test_tokenizer_from_other_source(tmp_path):
    # come la copia locale di oMLX: c'è solo chat_template.jinja
    synth.build(tmp_path / "src", tokenizer_dir=None)
    (tmp_path / "src" / "chat_template.jinja").write_text("{{ messages }}")
    synth.write_tokenizer(tmp_path / "tok")
    out = tmp_path / "out"
    main(["convert", str(tmp_path / "src"), "-o", str(out)])
    (out / "tokenizer.json").unlink(missing_ok=True)
    main(["fix-tokenizer", str(tmp_path / "src"), "-o", str(out),
          "--tokenizer-from", str(tmp_path / "tok")])
    _tokenizer_loads(out)


def test_tokenizer_falls_back_to_hf_repo(tmp_path, monkeypatch, capsys):
    import huggingface_hub

    src = tmp_path / "Models" / "nvidia" / "Nemotron-Test"
    synth.build(src, tokenizer_dir=None)
    synth.write_tokenizer(tmp_path / "hub")
    asked = []

    def fake_snapshot_download(repo_id, allow_patterns=None, **kw):
        asked.append((repo_id, allow_patterns))
        return str(tmp_path / "hub")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    out = tmp_path / "out"
    main(["convert", str(src), "-o", str(out)])
    assert asked and asked[0][0] == "nvidia/Nemotron-Test"
    assert not any("safetensors" in p and "index" not in p for p in asked[0][1])  # no pesi
    _tokenizer_loads(out)


def test_tokenizer_with_wrong_vocab_is_rejected(tmp_path, capsys):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    synth.build(tmp_path / "src", tokenizer_dir=None)
    big = {f"w{i}": i for i in range(1000)}
    big["<unk>"] = 1000
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(big, unk_token="<unk>")), unk_token="<unk>")
    tok.save_pretrained(str(tmp_path / "big"))
    out = tmp_path / "out"
    main(["convert", str(tmp_path / "src"), "-o", str(out), "--tokenizer-from",
          str(tmp_path / "big")])
    assert "non è il tokenizer di questo modello" in capsys.readouterr().out

import json

import mlx.core as mx
import numpy as np
import pytest

from nvmtp import formats
from nvmtp.checkpoint import Checkpoint
from nvmtp.cli import main
from nvmtp.mlx_export import mlx_model_for

from . import synth


def test_e2m1_e4m3_match_mlx_nvfp4():
    """La nostra decodifica NVFP4 coincide con quella nativa di MLX."""
    w = mx.random.normal((32, 128))
    wq, scales = mx.quantize(w, mode="nvfp4")[:2]
    ref = np.array(mx.dequantize(wq, scales, mode="nvfp4").astype(mx.float32))
    packed = np.array(wq).view(np.uint8)
    ours = formats.dequant_nvfp4(packed, np.array(scales), 1.0)
    np.testing.assert_array_equal(ours, ref)


def test_e4m3_lut():
    assert formats._E4M3[0x7E] == 448.0
    assert np.isnan(formats._E4M3[0x7F])
    assert formats._E4M3[0x38] == 1.0
    assert formats._E4M3[0x01] == 2.0 ** -9


def _logits(model):
    x = mx.array([[1, 5, 9, 200, 3, 77, 12, 4]])
    # MLX su CPU Linux: GatherMM solo in float32 (su Apple GPU non serve)
    model.set_dtype(mx.float32)
    return np.array(model(x).astype(mx.float32))


def _ref_model(exact):
    from mlx.utils import tree_flatten

    model = mlx_model_for(dict(synth.CONFIG))
    w = {k: mx.array(v) for k, v in exact.items() if not k.startswith("mtp.")}
    w = model.sanitize(w)
    model.load_weights(list(w.items()))
    expected = {k for k, _ in tree_flatten(model.parameters())}
    assert expected == set(w)
    return model


@pytest.mark.parametrize("prefix", ["", "language_model."])
def test_inspect_and_dequant(tmp_path, prefix, capsys):
    exact = synth.build(tmp_path / "src", prefix=prefix)
    ck = Checkpoint(tmp_path / "src")
    assert ck.prefix == prefix
    s = ck.summary()
    assert s["formats"]["nvfp4"] > 0 and s["formats"]["fp8"] > 0
    assert s["mtp_config"] == {"num_nextn_predict_layers": 1,
                               "mtp_hybrid_override_pattern": "*E"}
    assert len(ck.mtp_names()) == 6 + 2 * 4
    for n in ck.logical_names():
        np.testing.assert_array_equal(ck.load(n), exact[n], err_msg=n)
    main(["inspect", str(tmp_path / "src")])
    assert "mtp.layers.0.eh_proj.weight" in capsys.readouterr().out


@pytest.mark.parametrize("bits,tol", [(16, 0.01), (8, 0.05), (4, 0.4)])
def test_convert_roundtrip(tmp_path, bits, tol):
    from mlx_lm.utils import load_model

    exact = synth.build(tmp_path / "src")
    out = tmp_path / "out"
    main(["convert", str(tmp_path / "src"), "-o", str(out), "--bits", str(bits),
          "--shard-size-gb", "0.0001"])

    cfg = json.loads((out / "config.json").read_text())
    assert "quantization" in cfg if bits < 16 else "quantization" not in cfg
    assert len(list(out.glob("model-*.safetensors"))) > 1

    model, _ = load_model(out)
    got = _logits(model)
    ref = _logits(_ref_model(exact))
    rel = np.abs(got - ref).max() / np.abs(ref).max()
    assert rel < tol, rel
    # la MTP è finita in un file separato, non dentro il modello
    assert (out / "mtp.safetensors").exists()
    wm = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert not any(k.startswith("mtp.") for k in wm)
    if bits == 4:
        assert any(k.endswith(".scales") for k in wm)
        assert "backbone.layers.2.mixer.switch_mlp.fc1.scales" in wm
        assert "backbone.layers.0.norm.weight" in wm


@pytest.mark.parametrize("bits", [4, 16])
def test_extract_mtp(tmp_path, bits):
    exact = synth.build(tmp_path / "src", prefix="language_model.")
    out = tmp_path / "mtp"
    main(["extract-mtp", str(tmp_path / "src"), "-o", str(out), "--bits", str(bits)])
    w = mx.load(str(out / "mtp.safetensors"))
    meta = json.loads((out / "mtp_config.json").read_text())
    assert meta["mtp_config"]["num_nextn_predict_layers"] == 1
    assert meta["lm_prefix_stripped"] == "language_model."
    assert not any(k.startswith("backbone") for k in w)

    fc1 = "mtp.layers.0.mixer.switch_mlp.fc1"
    if bits == 4:
        assert w[f"{fc1}.weight"].dtype == mx.uint32
        deq = mx.dequantize(w[f"{fc1}.weight"], w[f"{fc1}.scales"], w[f"{fc1}.biases"])
        assert deq.shape == (4, 128, 64)
        ref = np.stack([exact[f"mtp.layers.0.mixer.experts.{e}.up_proj.weight"]
                        for e in range(4)])
        assert np.abs(np.array(deq.astype(mx.float32)) - ref).max() < 0.02
        eh = mx.dequantize(*(w[f"mtp.layers.0.eh_proj.{s}"]
                             for s in ("weight", "scales", "biases")))
        assert np.abs(np.array(eh.astype(mx.float32))
                      - exact["mtp.layers.0.eh_proj.weight"]).max() < 0.02
        # norme e router non quantizzati
        assert w["mtp.layers.0.enorm.weight"].dtype == mx.bfloat16
        assert w["mtp.layers.0.mixer.gate.weight"].dtype == mx.bfloat16
        assert meta["tensors"][f"{fc1}.weight"]["experts"] == 4
    else:
        assert w[f"{fc1}.weight"].shape == (4, 128, 64)
        assert not any(k.endswith(".scales") for k in w)
        np.testing.assert_allclose(
            np.array(w["mtp.layers.0.eh_proj.weight"].astype(mx.float32)),
            exact["mtp.layers.0.eh_proj.weight"], atol=1e-2)

"""Convert Google's official Flan-T5 T5X checkpoint (gs://t5-data, Apache-2.0) to a
transformers T5ForConditionalGeneration folder. Used when Hugging Face is unreachable;
scripts/download_flan_t5.sh fetches the checkpoint and runs this.

  python scripts/convert_flan_t5.py <t5x checkpoint dir> <sentencepiece.model> <out dir> [large|base]
"""
from __future__ import annotations

import gzip
import itertools
import json
import sys
from pathlib import Path

import numpy as np

SIZES = {"large": dict(d_model=1024, d_ff=2816, num_layers=24, num_heads=16),
         "base": dict(d_model=768, d_ff=2048, num_layers=12, num_heads=12)}


def read_zarr(d: Path) -> np.ndarray:
    """Minimal zarr v2 reader (gzip or no compressor, C order)."""
    meta = json.loads((d / ".zarray").read_text())
    shape, chunks, sep = meta["shape"], meta["chunks"], meta.get("dimension_separator", ".")
    out = np.empty(shape, dtype=np.dtype(meta["dtype"]))
    grid = [range((s + c - 1) // c) for s, c in zip(shape, chunks)]
    for idx in itertools.product(*grid):
        raw = (d / sep.join(map(str, idx))).read_bytes()
        if meta["compressor"]:
            assert meta["compressor"]["id"] == "gzip", meta["compressor"]
            raw = gzip.decompress(raw)
        block = np.frombuffer(raw, dtype=out.dtype).reshape(chunks)
        sl = tuple(slice(i * c, min((i + 1) * c, s)) for i, c, s in zip(idx, chunks, shape))
        out[sl] = block[tuple(slice(0, x.stop - x.start) for x in sl)]
    return out


def main(ck: str, spm: str, out: str, size: str = "large") -> None:
    import torch
    from transformers import T5Config, T5ForConditionalGeneration
    ck = Path(ck)
    t = lambda name: torch.from_numpy(read_zarr(ck / f"target.{name}").astype(np.float32))  # noqa: E731
    s = SIZES[size]
    cfg = T5Config(vocab_size=32128, d_kv=64, num_decoder_layers=s["num_layers"],
                   relative_attention_num_buckets=32, relative_attention_max_distance=128,
                   feed_forward_proj="gated-gelu", tie_word_embeddings=False,
                   decoder_start_token_id=0, pad_token_id=0, eos_token_id=1, **s)
    cfg.tie_word_embeddings = False  # Flan-T5 has a separate output layer (logits_dense)
    if hasattr(cfg, "scale_decoder_outputs"):
        cfg.scale_decoder_outputs = False
    sd = {"shared.weight": t("token_embedder.embedding"),
          "lm_head.weight": t("decoder.logits_dense.kernel").T,
          "encoder.final_layer_norm.weight": t("encoder.encoder_norm.scale"),
          "decoder.final_layer_norm.weight": t("decoder.decoder_norm.scale"),
          "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight":
              t("encoder.relpos_bias.rel_embedding").T,
          "decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight":
              t("decoder.relpos_bias.rel_embedding").T}
    sd["encoder.embed_tokens.weight"] = sd["decoder.embed_tokens.weight"] = sd["shared.weight"]
    att = lambda pre, src: {f"{pre}.{a}.weight": t(f"{src}.{b}.kernel").T  # noqa: E731
                            for a, b in (("q", "query"), ("k", "key"), ("v", "value"), ("o", "out"))}
    mlp = lambda pre, src: {f"{pre}.{a}.weight": t(f"{src}.{a}.kernel").T  # noqa: E731
                            for a in ("wi_0", "wi_1", "wo")}
    for i in range(s["num_layers"]):
        e, E = f"encoder.block.{i}.layer", f"encoder.layers_{i}"
        sd |= att(f"{e}.0.SelfAttention", f"{E}.attention")
        sd[f"{e}.0.layer_norm.weight"] = t(f"{E}.pre_attention_layer_norm.scale")
        sd |= mlp(f"{e}.1.DenseReluDense", f"{E}.mlp")
        sd[f"{e}.1.layer_norm.weight"] = t(f"{E}.pre_mlp_layer_norm.scale")
        d, D = f"decoder.block.{i}.layer", f"decoder.layers_{i}"
        sd |= att(f"{d}.0.SelfAttention", f"{D}.self_attention")
        sd[f"{d}.0.layer_norm.weight"] = t(f"{D}.pre_self_attention_layer_norm.scale")
        sd |= att(f"{d}.1.EncDecAttention", f"{D}.encoder_decoder_attention")
        sd[f"{d}.1.layer_norm.weight"] = t(f"{D}.pre_cross_attention_layer_norm.scale")
        sd |= mlp(f"{d}.2.DenseReluDense", f"{D}.mlp")
        sd[f"{d}.2.layer_norm.weight"] = t(f"{D}.pre_mlp_layer_norm.scale")
    model = T5ForConditionalGeneration(cfg)
    missing, unexpected = model.load_state_dict({k: v.contiguous() for k, v in sd.items()}, strict=False)
    missing = [m for m in missing if "relative_attention_bias" not in m or ".block.0." in m]
    assert not missing and not unexpected, (missing, unexpected)
    model.save_pretrained(out)
    import shutil
    shutil.copy(spm, Path(out) / "spiece.model")
    cj = Path(out) / "config.json"  # transformers 5 writes tie_word_embeddings=true here; fix it
    c = json.loads(cj.read_text()); c["tie_word_embeddings"] = False; cj.write_text(json.dumps(c, indent=2))
    back = T5ForConditionalGeneration.from_pretrained(out)
    assert not torch.equal(back.lm_head.weight, back.shared.weight), "output layer got tied"
    assert torch.equal(back.shared.weight, sd["shared.weight"]), "embeddings changed on reload"
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:])

ARG BASE=vllm/vllm-openai:v0.28.0
FROM ${BASE}

# v0.28.0 ships DFlash2 and accepts a quantized target lm_head, so the two
# patches this recipe used to carry are gone. What is left is the one thing that
# stops an NVFP4 drafter: the draft head precomputes context K/V with one fused
# GEMM over the raw `qkv_proj.weight` of every layer, which for a packed NVFP4
# weight is a uint8 [out, in/2] tensor -> "mat1 and mat2 shapes cannot be
# multiplied (8192x5120 and 2560x5120)" on the first profile run.
# The fallback below projects layer by layer through the layer's own quantized
# kernel: same columns, same layout, 5 GEMMs instead of 1.
# Only needed for profiles/dflash2-nvfp4draft.env; the bf16 drafter runs on the
# stock image.
RUN <<'SH'
set -eu
python3 - <<'PY'
p = "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_dflash.py"
s = open(p).read()

old_build = """        kv_weights = [a.qkv_proj.weight[a.q_size :] for a in layers_attn]
        self._fused_kv_weight = torch.cat(kv_weights, dim=0)
        if has_bias:"""
new_build = """        if layers_attn[0].qkv_proj.weight.dtype == torch.uint8:
            # Packed NVFP4: no plain weight matrix to fuse, project per layer.
            self._quantized_qkv = layers_attn
            self._fused_kv_weight = None
            self._fused_kv_bias = None
            has_bias = False
        else:
            self._quantized_qkv = None
            kv_weights = [a.qkv_proj.weight[a.q_size :] for a in layers_attn]
            self._fused_kv_weight = torch.cat(kv_weights, dim=0)
        if has_bias:"""

old_proj = """        all_kv_flat = F.linear(
            normed_context_states, self._fused_kv_weight, self._fused_kv_bias
        )"""
new_proj = """        if self._quantized_qkv is not None:
            all_kv_flat = torch.cat(
                [
                    a.qkv_proj(normed_context_states)[0][:, a.q_size :]
                    for a in self._quantized_qkv
                ],
                dim=-1,
            )
        else:
            all_kv_flat = F.linear(
                normed_context_states, self._fused_kv_weight, self._fused_kv_bias
            )"""

for old, new in ((old_build, new_build), (old_proj, new_proj)):
    assert s.count(old) == 1, f"upstream moved, patch does not apply:\n{old}"
    s = s.replace(old, new)
open(p, "w").write(s)
PY
python3 -c "import vllm.model_executor.models.qwen3_dflash2, vllm.v1.worker.gpu.spec_decode.dflash2.speculator"
SH

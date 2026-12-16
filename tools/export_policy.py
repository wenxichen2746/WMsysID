"""Policy ONNX (observation normalizer + 3 hidden ELU layers) -> raw float32 weights and a JSON header, read by js/policy.js and tools/g1env.py.
  uv run --with onnx --with numpy python tools/export_policy.py"""
import json, os, numpy as np, onnx
from onnx import numpy_helper as nh
HERE = os.path.dirname(os.path.abspath(__file__)); m = onnx.load(f"{HERE}/export/policy.onnx"); I = {i.name: nh.to_array(i) for i in m.graph.initializer}
ops = [n.op_type for n in m.graph.node]; assert ops == ["Sub", "Div", "Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm"], ops
div = [n for n in m.graph.node if n.op_type == "Div"][0].input[1]; lay = [(I[f"mlp.{k}.weight"], I[f"mlp.{k}.bias"]) for k in (0, 2, 4, 6)]
blob = np.concatenate([I["norm._mean"].ravel(), I[div].ravel()] + [np.concatenate((w.ravel(), b.ravel())) for w, b in lay]).astype("<f4")
out = f"{HERE}/../assets/policy"; os.makedirs(out, exist_ok=True); blob.tofile(f"{out}/weights.bin")
json.dump(dict(obs=99, layers=[[w.shape[1], w.shape[0]] for w, _ in lay], activation="elu", order="mean(99), std+eps(99), then per layer: weight (out x in, row-major), bias"), open(f"{out}/meta.json", "w"))
print("policy floats", blob.size)

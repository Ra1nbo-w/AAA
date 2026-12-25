"""Run from experiment 14 with PYTHONPATH=. after device preflight."""
from pathlib import Path
import csv
import hashlib
import numpy as np
import torch
from audit14 import read
from probe14 import temp


def feature_graph(model):
    # Copy the graph so the original model remains the reference.
    graph = model.inlined_graph.copy()
    outputs = list(graph.outputs())
    if len(outputs) != 1:
        raise ValueError("Expected a single image output")
    ops = {"aten::_convolution", "aten::conv2d", "aten::convolution"}
    nodes = [n for n in graph.nodes() if n.kind() in ops]
    if not nodes:
        raise RuntimeError("No accessible convolution in exported graph")
    head = nodes[-1]
    print("candidate head", head.scopeName(), head.kind())
    inputs = list(head.inputs())
    extra = [inputs[0], inputs[1], head.output()]
    packed = graph.create("prim::TupleConstruct", outputs + extra)
    graph.appendNode(packed)
    packed.output().setType(torch._C.TupleType([v.type() for v in outputs + extra]))
    graph.eraseOutput(0)
    graph.registerOutput(packed.output())
    graph.lint()
    return torch._C._create_function_from_graph("check_head16", graph)


@torch.inference_mode()
def main():
    assert temp() < 73
    weights = Path("../../MDER/weights/big-lama.pt")
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9"
    torch.set_num_threads(4)
    torch.manual_seed(1601)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    
    model = torch.jit.load(str(weights), map_location="cpu").eval()
    probe = feature_graph(model)
    torch._C._set_graph_executor_optimize(False)
    with open("inputs.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ids = sorted({r["id"] for r in rows})
    assert len(ids) == len({i.split("_")[0] for i in ids}) == 40
    for i in ids:
        heat = temp()
        if heat >= 73:
            raise RuntimeError("Temperature pause")
        data = {r["kind"]: read(r) for r in rows
                if r["id"] == i and r["kind"] in {"damaged", "masks"}}
        x = torch.tensor(data["damaged"]/255., device="cpu", dtype=torch.float32)
        x = x.permute(2, 0, 1)[None]
        mask = torch.tensor(data["masks"] > 0, device="cpu", dtype=torch.float32)[None,None]
        reference = model(x, mask)
        repeat = model(x, mask)
        output, features, weight, conv = probe(model._c, x, mask)
        print("repeat", (reference-repeat).abs().max().item(), "head", ((torch.sigmoid(conv)-output)*mask).abs().max().item())
        assert weight.ndim == 4 and weight.shape[0] == 3
        assert conv.shape == reference.shape == x.shape
        assert features.ndim == 4 and features.shape[1] == weight.shape[1] > 3
        assert torch.isfinite(features).all() and torch.isfinite(output).all()
        dh, dw = np.subtract(features.shape[-2:], x.shape[-2:])
        if not (0 <= dh < weight.shape[-2] and 0 <= dw < weight.shape[-1]
                and dh % 2 == dw % 2 == 0):
            raise ValueError("Check spatial alignment before proceeding")
        delta = (output - reference).abs().max().item()
        same = torch.equal((output.clamp(0,1)*255).round(), (reference.clamp(0,1)*255).round())
        print(i, list(features.shape), list(weight.shape), delta, same, heat, flush=True)
        if delta > 1e-6 or not same:
            raise RuntimeError("Replay mismatch")
    print("verified", len(ids))


if __name__ == "__main__":
    main()




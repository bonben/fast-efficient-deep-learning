"""Export a trained checkpoint (.pt saved by main.py) to a single ONNX file,
ready for the Raspberry Pi benchmark.

Example:
    python export_onnx.py abc123.pt --depth 14 --width 64 -o my-model.onnx

The architecture arguments must be the ones used for training. If you changed
resnet.py or the way main.py builds the model, adapt build_model() below.
"""
import argparse
import contextlib
import ctypes
import os
import sys

import onnx
import torch

from resnet import ResNet


def build_model(depth, width, groups):
    g = [groups, groups]
    if depth == 18:
        blocks = [(width, 1, g), (width, 1, g), (width * 2, 2, g), (width * 2, 1, g),
                  (width * 4, 2, g), (width * 4, 1, g), (width * 8, 2, g), (width * 8, 1, g)]
    elif depth == 14:
        blocks = [(width, 1, g), (width, 1, g), (width * 2, 2, g), (width * 2, 1, g),
                  (width * 4, 2, g), (width * 4, 1, g)]
    elif depth == 8:
        blocks = [(width, 1, g), (width * 2, 2, g), (width * 4, 2, g)]
    else:
        raise ValueError("Invalid depth")
    return ResNet(blocks)


@contextlib.contextmanager
def quiet():
    """Hide what the exporter prints (it dumps the whole graph when an attempt fails)."""
    sys.stdout.flush(), sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1), os.dup2(null, 2)
    try:
        yield
    finally:
        sys.stdout.flush(), sys.stderr.flush()
        try:
            ctypes.CDLL(None).fflush(None)  # the C side buffers its own output
        except Exception:
            pass
        os.dup2(saved[0], 1), os.dup2(saved[1], 2)
        for fd in (*saved, null):
            os.close(fd)


def export(model, path):
    """Write `model` to `path` as one self-contained ONNX file with a dynamic batch size.

    The benchmark sends float32 images in [0, 1], shape (N, 3, 32, 32), without any
    normalization: if you normalize the inputs for training, do it inside the model.
    """
    model = model.cpu().eval()
    names = dict(input_names=["input"], output_names=["logits"])
    dynamic = dict(dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    attempts = [  # first one that works; the benchmark accepts a fixed batch of 1, it is only slower to evaluate
        ("dynamic batch", dict(dynamo=False, **names, **dynamic)),
        ("dynamic batch", dict(**names, **dynamic)),  # older PyTorch: no 'dynamo' argument
        ("fixed batch of 1", dict(dynamo=False, **names)),
        ("fixed batch of 1", dict(**names)),
    ]
    for label, kwargs in attempts:
        dummy = torch.randn(1 if "dynamic_axes" not in kwargs else 2, 3, 32, 32)
        try:
            with quiet():
                torch.onnx.export(model, dummy, path, **kwargs)
            print(f"exported with a {label}")
            break
        except Exception as e:
            last = e
    else:
        raise last

    model_onnx = onnx.load(path)  # also reads a '.data' file if the exporter wrote one
    try:
        from onnxsim import simplify
        simplified, ok = simplify(model_onnx)
        if ok:
            model_onnx = simplified
    except Exception as e:
        print(f"onnx-simplifier skipped ({type(e).__name__})")
    onnx.save(model_onnx, path)  # everything in one file
    params = sum(int(torch.tensor(i.dims).prod()) for i in model_onnx.graph.initializer)
    print(f"{path}: {params:,} parameters stored")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("checkpoint", help="state dict saved by main.py (.pt)")
    parser.add_argument("--depth", type=int, default=18, help="ResNet depth")
    parser.add_argument("--width", type=int, default=64, help="ResNet width")
    parser.add_argument("--groups", type=int, default=1, help="ResNet groups")
    parser.add_argument("-o", "--output", default="trained-model.onnx", help="ONNX file to write")
    args = parser.parse_args()

    model = build_model(args.depth, args.width, args.groups)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    export(model, args.output)

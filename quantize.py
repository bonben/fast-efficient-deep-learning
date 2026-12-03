"""Quantize an ONNX model to 8-bit integers (post-training static quantization, onnxruntime).

Example:
    python3.11 -m pip install --user onnxruntime
    python3.11 quantize.py RUN_ID.onnx                  (writes RUN_ID-int8.onnx)
    python3.11 submit.py RUN_ID-int8.onnx

The weights become 8-bit integers (one scale per filter). The activations too: their ranges are
measured on a few training images (the calibration). No training is needed.
The quantized file keeps a float32 input in [0, 1] and float32 logits: the benchmark accepts it as it is.

To explore:
    --bits 4             weights on 4 bits (2 to 8). They are still stored in 8-bit integers, because
                         neither onnxruntime nor the processor computes on 4 bits: the accuracy is the
                         one of a 4-bit network, the latency is the one of the 8-bit file.
    --keep_first_last    with --bits: the first convolution and the dense layer stay on 8 bits
    --per_tensor         one scale per layer instead of one per filter
    --method percentile  how the range of the activations is chosen (minmax, percentile, entropy)
    --calibration 100    number of calibration images
"""
import argparse
import os
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from torchvision import datasets

HERE = os.path.dirname(os.path.abspath(__file__))


def cifar10(train):
    """CIFAR-10 as the model receives it everywhere (main.py, benchmark): float32 in [0, 1],
    shape (N, 3, 32, 32), no normalization, no augmentation. Returns images and labels."""
    data = datasets.CIFAR10(os.path.join(HERE, "datasets"), train=train, download=True)
    images = data.data.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    return images, np.array(data.targets)


def session(path):
    # On x86 processors with AVX2 but without VNNI (the machines of the room), the fast 8-bit kernel of
    # onnxruntime saturates on 16 bits and the accuracy of an int8 file drops by several points.
    # This option asks for the exact computation: same result as on the Raspberry Pi.
    options = ort.SessionOptions()
    options.add_session_config_entry("session.x64quantprecision", "1")
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def batch_size(sess):
    """Batch size expected by the model: None when it is dynamic."""
    n = sess.get_inputs()[0].shape[0]
    return n if isinstance(n, int) else None


class Calibration(CalibrationDataReader):
    """Gives the calibration images to the quantizer, batch by batch."""

    def __init__(self, images, input_name, batch):
        self.batches = iter([{input_name: images[i:i + batch]} for i in range(0, len(images), batch)])

    def get_next(self):
        return next(self.batches, None)


def accuracy(path, images, labels):
    """Test accuracy of an ONNX file with onnxruntime on the CPU."""
    sess = session(path)
    name, step = sess.get_inputs()[0].name, batch_size(sess) or 500
    correct = 0
    for i in range(0, len(images), step):
        correct += (sess.run(None, {name: images[i:i + step]})[0].argmax(1) == labels[i:i + step]).sum()
    return correct / len(images)


METHODS = {"minmax": CalibrationMethod.MinMax,          # the smallest and the largest value seen
           "percentile": CalibrationMethod.Percentile,  # the range that holds 99.999 % of the values
           "entropy": CalibrationMethod.Entropy}        # the range that best keeps the distribution


def weight_tensors(model):
    """The weights of the convolutions and of the dense layer of an ONNX graph, in the order of the network."""
    initializers = {t.name: t for t in model.graph.initializer}
    return [initializers[n.input[1]] for n in model.graph.node
            if n.op_type in ("Conv", "Gemm", "MatMul") and n.input[1] in initializers]


def round_weights(path, bits, per_channel=True, keep_first_last=False):
    """Round the weights of an ONNX file to 2^bits - 1 levels (symmetric, one scale per filter or per layer).
    The values stay float32 in the file: this is what a `bits`-bit network would compute.
    Returns the size of the weights in bytes if they were stored on `bits` bits."""
    model = onnx.load(path)
    tensors = weight_tensors(model)
    levels, stored = 2 ** (bits - 1) - 1, 0  # 4 bits: integers from -7 to 7
    for i, tensor in enumerate(tensors):
        w = numpy_helper.to_array(tensor)
        if keep_first_last and i in (0, len(tensors) - 1):
            stored += w.size  # 8 bits
            continue
        axes = (1, 2, 3) if per_channel and w.ndim == 4 else None  # one scale per filter: convolutions only
        scale = np.abs(w).max(axis=axes, keepdims=True) / levels
        scale[scale == 0] = 1
        tensor.CopyFrom(numpy_helper.from_array((np.round(w / scale) * scale).astype(np.float32), tensor.name))
        stored += w.size * bits / 8
    onnx.save(model, path)
    return stored


def quantize(source, target, calibration_images, per_channel=True, method="minmax", bits=8, keep_first_last=False):
    """Returns the size in bytes that the weights would take on `bits` bits (None for 8 bits: the size of the file)."""
    sess = session(source)
    name, batch = sess.get_inputs()[0].name, batch_size(sess) or 100
    stored = None
    with tempfile.TemporaryDirectory() as tmp:
        # Preparation asked by onnxruntime: shapes of all the tensors, BatchNorm merged into the convolutions.
        prepared = os.path.join(tmp, "prepared.onnx")
        quant_pre_process(source, prepared, skip_symbolic_shape=True)
        if bits < 8:
            stored = round_weights(prepared, bits, per_channel, keep_first_last)
        quantize_static(
            prepared, target, Calibration(calibration_images, name, batch),
            quant_format=QuantFormat.QDQ,      # QuantizeLinear / DequantizeLinear nodes around each operator
            per_channel=per_channel,           # one scale per filter for the weights
            activation_type=QuantType.QUInt8,  # activations: unsigned 8 bits
            weight_type=QuantType.QInt8,       # weights: signed 8 bits
            calibrate_method=METHODS[method],
        )
    onnx.save(onnx.load(target), target)  # one self-contained file
    return stored


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("model", help="ONNX file written by main.py, prune.py or export_onnx.py")
    parser.add_argument("--calibration", type=int, default=500, help="Number of training images used for the calibration")
    parser.add_argument("--per_tensor", action="store_true", help="One scale per layer for the weights instead of one per filter")
    parser.add_argument("--method", choices=list(METHODS), default="minmax",
                        help="How the range of the activations is chosen from the calibration images")
    parser.add_argument("--bits", type=int, default=8, choices=range(2, 9),
                        help="Bits of the weights (below 8: rounded to fewer levels, still stored and computed on 8 bits)")
    parser.add_argument("--keep_first_last", action="store_true",
                        help="With --bits below 8: the first convolution and the dense layer stay on 8 bits")
    parser.add_argument("-o", "--output", help="Quantized ONNX file to write (default: MODEL-int8.onnx, or MODEL-int4.onnx with --bits 4)")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the choice of the calibration images")
    args = parser.parse_args()
    output = args.output or os.path.splitext(args.model)[0] + f"-int{args.bits}.onnx"

    train_images, _ = cifar10(train=True)
    chosen = np.random.default_rng(args.seed).choice(len(train_images), args.calibration, replace=False)
    stored = quantize(args.model, output, train_images[chosen], not args.per_tensor, args.method, args.bits,
                      args.keep_first_last)

    test_images, test_labels = cifar10(train=False)
    print(f"{'file':<32}{'size':>12}{'test accuracy':>16}")
    for path in (args.model, output):
        size = os.path.getsize(path) + (os.path.getsize(path + ".data") if os.path.exists(path + ".data") else 0)
        print(f"{os.path.basename(path):<32}{size / 1e3:>9.1f} kB{100 * accuracy(path, test_images, test_labels):>14.2f} %")
    if stored is not None:
        print(f"Weights on {args.bits} bits: {stored / 1e3:.1f} kB if they were stored on {args.bits} bits "
              f"(in this file they take 8 bits each, and the latency is the one of an 8-bit network)")
    print(f"Measure it on the Raspberry Pi with:\n  python3.11 submit.py {output}")

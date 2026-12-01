"""Quantize an ONNX model to 8-bit integers (post-training static quantization, onnxruntime).

Example:
    python3.11 -m pip install --user onnxruntime
    python3.11 quantize.py RUN_ID.onnx                  (writes RUN_ID-int8.onnx)
    python3.11 submit.py RUN_ID-int8.onnx

The weights become 8-bit integers (one scale per filter). The activations too: their ranges are
measured on a few training images (the calibration). No training is needed.
The quantized file keeps a float32 input in [0, 1] and float32 logits: the benchmark accepts it as it is.
"""
import argparse
import os
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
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
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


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


def quantize(source, target, calibration_images, per_channel=True):
    sess = session(source)
    name, batch = sess.get_inputs()[0].name, batch_size(sess) or 100
    with tempfile.TemporaryDirectory() as tmp:
        # Preparation asked by onnxruntime: shapes of all the tensors, BatchNorm merged into the convolutions.
        prepared = os.path.join(tmp, "prepared.onnx")
        quant_pre_process(source, prepared, skip_symbolic_shape=True)
        quantize_static(
            prepared, target, Calibration(calibration_images, name, batch),
            quant_format=QuantFormat.QDQ,      # QuantizeLinear / DequantizeLinear nodes around each operator
            per_channel=per_channel,           # one scale per filter for the weights
            activation_type=QuantType.QUInt8,  # activations: unsigned 8 bits
            weight_type=QuantType.QInt8,       # weights: signed 8 bits
        )
    onnx.save(onnx.load(target), target)  # one self-contained file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("model", help="ONNX file written by main.py, prune.py or export_onnx.py")
    parser.add_argument("--calibration", type=int, default=500, help="Number of training images used for the calibration")
    parser.add_argument("--per_tensor", action="store_true", help="One scale per layer for the weights instead of one per filter")
    parser.add_argument("-o", "--output", help="Quantized ONNX file to write (default: MODEL-int8.onnx)")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the choice of the calibration images")
    args = parser.parse_args()
    output = args.output or os.path.splitext(args.model)[0] + "-int8.onnx"

    train_images, _ = cifar10(train=True)
    chosen = np.random.default_rng(args.seed).choice(len(train_images), args.calibration, replace=False)
    quantize(args.model, output, train_images[chosen], per_channel=not args.per_tensor)

    test_images, test_labels = cifar10(train=False)
    print(f"{'file':<32}{'size':>12}{'test accuracy':>16}")
    for path in (args.model, output):
        size = os.path.getsize(path) + (os.path.getsize(path + ".data") if os.path.exists(path + ".data") else 0)
        print(f"{os.path.basename(path):<32}{size / 1e3:>9.1f} kB{100 * accuracy(path, test_images, test_labels):>14.2f} %")
    print(f"Measure it on the Raspberry Pi with:\n  python3.11 submit.py {output}")

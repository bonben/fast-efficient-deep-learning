"""Measure one ONNX model on the Raspberry Pi: checks, latency, accuracy.

Usage: python mesure.py model.onnx cifar10_test.npz
Prints one JSON object on the last line of stdout:
  {"ok": true, ...measurements...}  or  {"ok": false, "error": "..."}
Deterministic: same file, same numbers (up to timing noise).
"""
import gc
import glob
import json
import os
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np

LATENCY_CORE = 3          # core used for the single-thread latency measurement
WARMUP = 30
MIN_RUNS = 200
MAX_LATENCY_SECONDS = 20  # stop the latency loop after this time
MAX_ACCURACY_SECONDS = 900
ACCURACY_THREADS = 4


class Refused(Exception):
    pass


def vcgencmd(*args):
    try:
        return subprocess.run(["vcgencmd", *args], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def temperature():
    out = vcgencmd("measure_temp")  # temp=41.7'C
    try:
        return float(out.split("=")[1].split("'")[0])
    except Exception:
        return None


def rss_mb(field="VmRSS"):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def reset_peak():
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass


def profile(raw, name, x):
    """Share of the inference time spent in each operator type (onnxruntime profiler)."""
    import onnxruntime as ort

    with tempfile.TemporaryDirectory() as tmp:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        opts.enable_profiling = True
        opts.profile_file_prefix = os.path.join(tmp, "prof")
        sess = ort.InferenceSession(raw, opts, providers=["CPUExecutionProvider"])
        for _ in range(20):
            sess.run(None, {name: x})
        sess.end_profiling()
        files = glob.glob(os.path.join(tmp, "prof*"))
        with open(files[0]) as f:
            events = json.load(f)
    per_op = {}
    for ev in events:
        if ev.get("cat") == "Node" and ev.get("name", "").endswith("_kernel_time"):
            op = ev.get("args", {}).get("op_name", "?")
            per_op[op] = per_op.get(op, 0) + ev.get("dur", 0)
    total = sum(per_op.values()) or 1
    return {op: round(d / total, 4) for op, d in sorted(per_op.items(), key=lambda kv: -kv[1])}


def warm_runtime():
    """Run a trivial model once, so that the fixed cost of onnxruntime itself is not
    counted in the memory attributed to the submitted model."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    g = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])], "warm",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 32, 32])])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.log_severity_level = 3
    s = ort.InferenceSession(m.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    s.run(None, {"x": np.zeros((1, 3, 32, 32), np.float32)})


def check_model(raw):
    import onnx

    try:
        model = onnx.load_model_from_string(raw)
    except Exception as e:
        raise Refused(f"not a valid ONNX file ({type(e).__name__})")
    for init in model.graph.initializer:
        if init.data_location == onnx.TensorProto.EXTERNAL:
            raise Refused(
                "the weights are stored in a separate '.data' file. Submit with submit.py, "
                "which packs everything in one file, or re-save with onnx.save(onnx.load(path), path)."
            )
    try:
        onnx.checker.check_model(model)
    except Exception as e:
        raise Refused(f"onnx.checker rejects the model: {str(e)[:300]}")

    init_names = {i.name for i in model.graph.initializer}
    inputs = [i for i in model.graph.input if i.name not in init_names]
    if len(inputs) != 1:
        raise Refused(f"the model must have exactly one input, found {len(inputs)}")
    inp = inputs[0]
    ttype = inp.type.tensor_type
    if ttype.elem_type not in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16):
        raise Refused("the input must be float32 (or float16): images are sent as floats in [0, 1]")
    dims = [d.dim_value if d.HasField("dim_value") else None for d in ttype.shape.dim]
    if len(dims) != 4 or dims[1:] != [3, 32, 32]:
        raise Refused(f"the input shape must be (N, 3, 32, 32), found {dims}")
    if len(model.graph.output) < 1:
        raise Refused("the model has no output")

    params = 0
    nonzero = 0
    for init in model.graph.initializer:
        arr = onnx.numpy_helper.to_array(init)
        params += arr.size
        nonzero += int(np.count_nonzero(arr))
    ops = {}
    for node in model.graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1
    nodes = len(model.graph.node)
    del model
    return {
        "input_name": inp.name,
        "batch": dims[0],  # None when dynamic
        "half": ttype.elem_type == onnx.TensorProto.FLOAT16,
        "params": int(params),
        "nonzero_params": nonzero,
        "nodes": nodes,
        "ops": ops,
    }


def session(raw, threads):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    try:
        return ort.InferenceSession(raw, opts, providers=["CPUExecutionProvider"])
    except Exception as e:
        raise Refused(f"onnxruntime cannot load the model: {str(e)[:300]}")


def main(model_path, data_path):
    with open(model_path, "rb") as f:
        raw = f.read()
    info = check_model(raw)
    dtype = np.float16 if info["half"] else np.float32
    name = info["input_name"]

    data = np.load(data_path)
    images, labels = data["images"], data["labels"]  # uint8 (10000, 3, 32, 32), int64 (10000,)

    temp_before = temperature()

    # 1. Latency: one image at a time, one thread, one fixed core.
    all_cores = os.sched_getaffinity(0)
    core = LATENCY_CORE if LATENCY_CORE in all_cores else max(all_cores)
    os.sched_setaffinity(0, {core})
    warm_runtime()
    gc.collect()
    rss_before = rss_mb()
    reset_peak()
    sess = session(raw, 1)
    n = info["batch"] or 1
    x = (images[:n].astype(np.float32) / 255.0).astype(dtype)
    try:
        out = sess.run(None, {name: x})[0]
    except Exception as e:
        raise Refused(f"inference fails: {str(e)[:300]}")
    out = np.asarray(out)
    if out.ndim != 2 or out.shape != (n, 10):
        raise Refused(f"the first output must have shape (N, 10), found {tuple(out.shape)}")
    for _ in range(WARMUP):
        sess.run(None, {name: x})
    times = []
    start = time.perf_counter()
    while len(times) < MIN_RUNS and time.perf_counter() - start < MAX_LATENCY_SECONDS:
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        times.append(time.perf_counter() - t0)
    times = np.array(times) / n * 1000.0  # ms per image
    latency = float(np.median(times))
    memory = max(0.0, rss_mb("VmHWM") - rss_before)  # what loading and running the model adds
    del sess
    try:
        time_per_op = profile(raw, name, x)
    except Exception:
        time_per_op = {}
    os.sched_setaffinity(0, all_cores)

    # 2. Accuracy on the 10,000 CIFAR-10 test images.
    step = info["batch"] or 100
    expected = latency / 1000.0 * len(images) / 2.0  # rough, 4 threads
    if expected > MAX_ACCURACY_SECONDS:
        raise Refused(
            f"too slow: {latency:.1f} ms per image, the accuracy pass would exceed "
            f"{MAX_ACCURACY_SECONDS // 60} minutes"
        )
    sess = session(raw, ACCURACY_THREADS)
    correct = 0
    t0 = time.perf_counter()
    for i in range(0, len(images), step):
        batch = images[i:i + step]
        real = len(batch)
        if real < step:  # static batch: pad the last one
            batch = np.concatenate([batch, np.zeros((step - real, 3, 32, 32), np.uint8)])
        x = (batch.astype(np.float32) / 255.0).astype(dtype)
        pred = np.asarray(sess.run(None, {name: x})[0]).argmax(axis=1)[:real]
        correct += int((pred == labels[i:i + real]).sum())
        if time.perf_counter() - t0 > MAX_ACCURACY_SECONDS:
            raise Refused(f"too slow: the accuracy pass exceeds {MAX_ACCURACY_SECONDS // 60} minutes")
    accuracy_seconds = time.perf_counter() - t0

    throttled = vcgencmd("get_throttled").split("=")[-1]
    return {
        "ok": True,
        "accuracy": correct / len(images),
        "latency_ms": latency,
        "latency_p90_ms": float(np.percentile(times, 90)),
        "latency_runs": int(len(times)),
        "params": info["params"],
        "nonzero_params": info["nonzero_params"],
        "size_bytes": len(raw),
        "nodes": info["nodes"],
        "ops": info["ops"],
        "batch": info["batch"],
        "memory_mb": memory,
        "throughput_ips": len(images) / accuracy_seconds,
        "time_per_op": time_per_op,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "accuracy_seconds": accuracy_seconds,
        "temp_before": temp_before,
        "temp_after": temperature(),
        "throttled": throttled,
    }


if __name__ == "__main__":
    try:
        result = main(sys.argv[1], sys.argv[2])
    except Refused as e:
        result = {"ok": False, "error": str(e)}
    except MemoryError:
        result = {"ok": False, "error": "out of memory on the Raspberry Pi"}
    except Exception as e:  # unexpected: keep the trace short, the server logs the rest
        result = {"ok": False, "error": f"unexpected failure: {type(e).__name__}: {str(e)[:300]}"}
    print(json.dumps(result))

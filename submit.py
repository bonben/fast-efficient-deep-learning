"""Submit an ONNX model to the Raspberry Pi benchmark and wait for the result.

Example:
    python submit.py trained-model.onnx --group NAME --code CLASSCODE

The server address, group and code can also be set once in the environment:
    export EFFDL_SERVER=...  EFFDL_GROUP=...  EFFDL_CODE=...
Only the standard library is needed (onnx is used if present, to pack the weights
in a single file).
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid

DEFAULT_SERVER = "https://roustam.tail998fff.ts.net:8443"


def read_model(path):
    """Bytes of the model, with external '.data' weights packed inside if there are any."""
    if os.path.exists(path + ".data"):  # weights stored next to the file: pack them inside
        import onnx
        return onnx.load(path).SerializeToString()
    with open(path, "rb") as f:  # the file as it is: the results page recognizes it by its content
        return f.read()


def call(url, data=None, headers=None):
    req = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read())
        except Exception:
            return {"ok": False, "error": f"HTTP {e.code}"}


def multipart(fields, filename, content):
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                 f"Content-Type: application/octet-stream\r\n\r\n".encode() + content + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), {"Content-Type": f"multipart/form-data; boundary={boundary}"}


def main():
    p = argparse.ArgumentParser(description="Submit an ONNX model to the Raspberry Pi benchmark.")
    p.add_argument("model", help="ONNX file")
    p.add_argument("--group", default=os.environ.get("EFFDL_GROUP"), help="group name (letters, digits, - and _)")
    p.add_argument("--code", default=os.environ.get("EFFDL_CODE"), help="class code given by the teacher")
    p.add_argument("--server", default=os.environ.get("EFFDL_SERVER", DEFAULT_SERVER), help="benchmark address")
    p.add_argument("--no-wait", action="store_true", help="do not wait for the measurement")
    args = p.parse_args()
    saved = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".effdl.json")  # written by main.py
    if (not args.group or not args.code) and os.path.isfile(saved):
        with open(saved) as f:
            identity = json.load(f)
        args.group, args.code = args.group or identity.get("group"), args.code or identity.get("code")
    if not args.group or not args.code:
        sys.exit("give --group and --code (or set EFFDL_GROUP and EFFDL_CODE)")
    server = args.server.rstrip("/")

    raw = read_model(args.model)
    print(f"Sending {args.model} ({len(raw) / 1e6:.2f} MB) to {server} as '{args.group}'")
    body, headers = multipart({"group": args.group, "code": args.code}, os.path.basename(args.model), raw)
    try:
        r = call(server + "/api/submit", body, headers)
    except Exception as e:
        sys.exit(f"cannot reach the server: {e}")
    if not r.get("ok"):
        sys.exit(f"Refused: {r.get('error')}")
    sid = r["id"]
    print(f"Submission {sid} accepted{' (same file already submitted)' if r.get('duplicate') else ''}: "
          f"{server}/s/{sid}")
    if args.no_wait:
        return

    last = None
    while True:
        try:
            s = call(f"{server}/api/submission/{sid}")
        except Exception:
            time.sleep(5)
            continue
        state = s.get("etat")
        if state in ("done", "failed"):
            break
        msg = "being measured..." if state == "running" else f"waiting, {s.get('position')} before you"
        if msg != last:
            print("  " + msg)
            last = msg
        time.sleep(3)

    res = s["resultat"]
    if state == "failed":
        sys.exit(f"Refused: {res.get('error')}")
    print(f"  accuracy      {res['accuracy'] * 100:.2f} %")
    print(f"  latency       {res['latency_ms']:.3f} ms per image (1 thread, median)")
    print(f"  throughput    {res['throughput_ips']:.0f} images/s (4 threads)")
    print(f"  memory        {res['memory_mb']:.1f} MB added by the model")
    print(f"  file size     {res['size_bytes'] / 1e6:.3f} MB")
    print(f"  parameters    {res['params']:,} ({res['nonzero_params']:,} non-zero)")
    top = sorted(res.get("time_per_op", {}).items(), key=lambda kv: -kv[1])[:4]
    if top:
        print("  time spent    " + ", ".join(f"{op} {share * 100:.0f} %" for op, share in top))
    print(f"Leaderboard: {server}/")


if __name__ == "__main__":
    main()

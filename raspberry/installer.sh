#!/bin/bash
# Installe ou met à jour le serveur de mesure sur la Raspberry Pi, depuis berthier.
# Usage : ./installer.sh [hôte ssh]   (défaut : raspberry)
set -euo pipefail
PI=${1:-raspberry}
ICI=$(cd "$(dirname "$0")" && pwd)
CIFAR=${CIFAR:-$ICI/../datasets/cifar-10-batches-py/test_batch}

ssh "$PI" 'mkdir -p ~/effdl-bench/app ~/effdl-bench/soumissions'
rsync -a "$ICI/serveur.py" "$ICI/mesure.py" "$PI:effdl-bench/app/"

if ! ssh "$PI" 'test -f ~/effdl-bench/cifar10_test.npz'; then
  python3 - "$CIFAR" /tmp/cifar10_test.npz <<'PY'
import pickle, sys, numpy as np
d = pickle.load(open(sys.argv[1], "rb"), encoding="bytes")
np.savez(sys.argv[2], images=d[b"data"].reshape(-1, 3, 32, 32).astype(np.uint8),
         labels=np.array(d[b"labels"], dtype=np.int64))
PY
  rsync -a /tmp/cifar10_test.npz "$PI:effdl-bench/"
  rm /tmp/cifar10_test.npz
fi

ssh "$PI" 'set -e
  cd ~/effdl-bench
  [ -d venv ] || python3 -m venv venv
  venv/bin/pip -q install --upgrade pip
  venv/bin/pip -q install numpy onnx onnxruntime flask waitress
  [ -f code.txt ] || (python3 -c "import secrets; print(\"see-\" + secrets.token_hex(3))" > code.txt)'
scp -q "$ICI/effdl-bench.service" "$PI:/tmp/effdl-bench.service"
ssh "$PI" 'sudo mv /tmp/effdl-bench.service /etc/systemd/system/ && sudo systemctl daemon-reload &&
  sudo systemctl enable -q effdl-bench && sudo systemctl restart effdl-bench && sleep 2 &&
  systemctl is-active effdl-bench && echo "code de la classe : $(cat ~/effdl-bench/code.txt)"'

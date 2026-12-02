# Fast track: Efficient Deep Learning

First, join the discord server for this fast track: https://discord.gg/KF5CEhx8

## 1. Train a first ResNet on CIFAR-10

On the machines of the room, use `python3.11` (the default Python has an older PyTorch that cannot run this code).

Install the missing libraries in your home directory:
```bash
python3.11 -m pip install --user torchinfo onnx
```

Launch a first training (a small ResNet-8, 30 epochs, about 3 seconds per epoch on the RTX 3060 of the room),
with the class code given by the teacher:
```bash
python3.11 main.py --code CLASS_CODE
```
The code is remembered (in `.effdl.json`): afterwards, `python3.11 main.py` is enough. Your group is named after
your machine (`kaboul`, `herat`, ...): it is your name on the results page and on the leaderboard, all week.

### Page of the course

https://roustam.tail998fff.ts.net:10000 gives the slides, the quiz, the results of the class and the ONNX benchmark.

### Shared work

Every run sends its architecture, its hyperparameters, its loss and accuracy curves, its command line and its
ONNX file to the **results page**. No account is needed. The page shows all the runs of the class: hover a point
to see a run, copy its command line to start again from it. It is the shared lab notebook of the class, and the
teacher uses it during the course. Describe what a run tests with `--note "..."`.
The result of a run is the accuracy of its **last** epoch.

Each run is also written to `runs/RUN_ID.json`; if the results server cannot be reached, the training goes on.

### Architecture

`resnet.py` builds any ResNet from four arguments of `main.py`:

| Argument | Meaning | Default |
|---|---|---|
| `--blocks` | residual blocks in each stage | `1 1 1` |
| `--widths` | feature maps of each stage (a single value is doubled at every stage) | `16` |
| `--groups` | groups of the 3x3 convolutions of the blocks; one value, or one per stage (`1 4 4`) | `1` |
| `--separable` | depthwise separable convolutions (3x3 depthwise + 1x1) in the blocks; alone for the whole network, or one 0/1 per stage (`0 1 1`) | off |

The first stage works at 32x32, every following stage divides the resolution by 2.

```bash
python3.11 main.py                                   # ResNet-8, widths 16-32-64
python3.11 main.py --blocks 2 2 2 --widths 64        # ResNet-14, widths 64-128-256
python3.11 main.py --blocks 2 2 2 2 --widths 64      # ResNet-18
python3.11 main.py --blocks 1 2 1 --widths 24 40 96  # any combination
python3.11 main.py --blocks 2 2 2 --widths 64 --groups 4
python3.11 main.py --blocks 2 2 2 --widths 64 --separable
python3.11 main.py --blocks 2 2 2 --widths 64 --separable 0 1 1   # standard first stage, then separable
```
`--export_only` prints the number of parameters and writes `architecture.onnx` without training.

The slides of the course are in `cours/`.

## 2. Introductory course on Deep Learning

The folder `efficient-deep-learning` contains all of the materials for the full course "Efficient Deep Learning".
We are going to go through only a subset of the materials during this fast track.
Starting with `intro.pdf`, which contains an overview of the course and `course1.pdf`, which covers the basics of deep learning.

The content of the course is very close to the one presented earlier in https://gbourmaud.github.io/files/intro_deep_learning/cours/Cours_2025_2026_DL_1.pdf

We will see again with a new presentation, and will complete with a quizz destined to see neural networks under a different angle, their complexity: what are the number of parameters and the number of operations involved in each layer of a neural network during inference.

The address of the quiz is given during the session.

## 3. Create a ResNet-12 model

Your task is to find the arguments of `main.py` that build the ResNet-12 stored in `resnet12-ref.onnx`.
You can visualize the onnx files using Netron: https://netron.app

To look at an architecture without training it, add `--export_only`: `main.py` writes `architecture.onnx`.

You should aim to have the same architecture in `architecture.onnx` as in the reference onnx (`resnet12-ref.onnx`).

## 4. Course 2: Data Augmentation and Regularization

The document `efficient-deep-learning/course2.pdf` contains the materials for the second course on Data Augmentation and Regularization.

## 5. Application: Cutmix

In the `main.py`, Mixup is already implemented.
You will implement Cutmix as an additional data augmentation technique.
Add it using the `v2.CutMix` class of torchvision.
Visualize the input images (`--show_batch`) after applying Cutmix to verify your implementation and compare the results with Mixup.

## EXP

The goal of the class (as a team) is to find the best tradeoff #params vs accuracy on CIFAR-10 dataset.
You will launch experiments during the night. Organize yourselves to explore different hyperparameters (learning rate, batch size, weight decay, model depth/width, data augmentation techniques, etc.). And monitor them on the results page.

The whole class receives **one unique grade**, determined by the **best model** on the leaderboard.

* **Condition:** Accuracy > 90% (otherwise **0/20**).
* **Score:** Linear interpolation based on model size.
    * ~11.2M params (Standard ResNet-18) = **10/20**
    * ≤ 100k params = **20/20**

**Organize yourselves** to find the best model.

## 6. Course 3: Pruning
The document `efficient-deep-learning/course3.pdf` contains the materials for the third course on Pruning.

## 7. Application: Pruning our ResNets
Refer to the `efficient-deep-learning/lab3.md` for the lab session on pruning and quantization.
Update the parameter count extracted from torchinfo.summary in `main.py` before and after pruning to verify the reduction in model size.

## 9 Course 4: Factorization

The document `efficient-deep-learning/course4.pdf` contains the materials for the fourth course on Factorization.

## 10. Application: Depthwise Separable Convolutions and Grouped Convolutions

Modify the ResNet-12 architecture to use Depthwise Separable Convolutions or Grouped Convolutions instead of standard convolutions.
Compare the performance and parameter count of the modified model with the original ResNet-12 model.


## 11. Deployment: measure your model on a Raspberry Pi 5

Parameter count is only a proxy. In this part, your model runs on a real embedded target, a Raspberry Pi 5
(Cortex-A76), and you get back what actually matters there: accuracy on the CIFAR-10 test set, latency
(one image, one thread), throughput (4 threads), memory used by the model, file size, and where the inference
time goes, operator by operator.

You only send an ONNX file: no code runs on the board. The board measures one model at a time; submissions wait
in a queue.

1. `main.py` writes `RUN_ID.onnx` at the end of each training. To export a checkpoint again
   (the architecture is stored in the checkpoint):
   ```bash
   python3.11 export_onnx.py YOUR_RUN_ID.pt -o my-model.onnx
   ```

2. Submit it (your group and the class code are those remembered by `main.py`):
   ```bash
   python3.11 submit.py RUN_ID.onnx
   ```
   You can also upload the file from the leaderboard web page (address below).

3. Read the leaderboard: https://roustam.tail998fff.ts.net:8443 Click on your group to see the details of a submission.

Rules of the measurement:

* Input: float32 images in [0, 1], shape (N, 3, 32, 32), **not normalized**. If you normalize your inputs for
  training, put the normalization inside the model.
* Output: logits of shape (N, 10).
* One self-contained file, 64 MB at most. `submit.py` packs a separate `.data` weight file if there is one.
* A model is ranked when its accuracy reaches 90 %. Ranked models are sorted by latency.

Things to try: does a model with fewer parameters always run faster? What do grouped or depthwise convolutions
change on the board? Does a pruned model (many zero weights) run faster? Look at the "where the time goes" table.

## 12. Compression: distillation, pruning, quantization

Three tools start from a trained network. A checkpoint `RUN_ID.pt` holds the architecture and the weights.
Every tool sends its run to the results page (except `quantize.py`, which does not train) and writes an ONNX
file for the benchmark.

### Fine-tuning and knowledge distillation (`main.py`)

```bash
python3.11 main.py --init RUN_ID.pt --epochs 5 -lr 0.01      # start from a checkpoint (its architecture is used)
python3.11 main.py --teacher RUN_ID.pt                       # a ResNet-8 that imitates a trained network
python3.11 main.py --blocks 2 2 2 --widths 16 --teacher RUN_ID.pt --temperature 4 --alpha 0.9
```
With `--teacher`, the loss is `alpha * T^2 * KL(teacher_T || student_T) + (1 - alpha) * cross-entropy`: the
student imitates the outputs of the teacher softened by the temperature `T`, and still learns the true labels.
The teacher is frozen. `--seed` fixes the initial weights and the order of the images: compare a student with
and without teacher on several seeds, the difference between two seeds is not negligible.

### Pruning (`prune.py`)

```bash
python3.11 prune.py RUN_ID.pt --amount 0.8                             # unstructured, 5 epochs of fine-tuning
python3.11 prune.py RUN_ID.pt --amount 0.5 --structured --epochs 10    # structured
```
* Unstructured: the fraction `--amount` of the weights of the convolutions and of the dense layer with the
  smallest absolute value is set to zero, over the whole network. The tensors keep their shape: the number of
  parameters does not change, the number of non-zero weights does (printed, and sent with the run).
* `--structured`: in each residual block, the fraction `--amount` of the filters of the first convolution
  (smallest L1 norms) is removed, with the matching inputs of the second convolution. The shortcuts are not
  touched. The network is rebuilt with narrower layers: fewer parameters, fewer operations. Not available for
  grouped convolutions.

The accuracy is printed before pruning, after pruning and after the fine-tuning (`--epochs`, `--lr`, and the
other training arguments of `main.py`; `--epochs 0` to skip it). The pruned checkpoint can be pruned again,
exported, quantized. A later training with `main.py --init` would not keep the zeros of an unstructured pruning.

To explore:

| Argument | Effect |
|---|---|
| `--steps 4` | reach `--amount` in 4 steps, each followed by a fine-tuning of `--epochs` / 4 epochs |
| `--criterion random` | remove random weights or filters instead of the smallest ones (a control) |
| `--local` | unstructured: the same fraction in every layer instead of a ranking over the whole network |
| `--sensitivity` | prune one layer at a time, without fine-tuning, print the accuracy of each, and stop |

### 8-bit quantization (`quantize.py`)

```bash
python3.11 -m pip install --user onnxruntime
python3.11 quantize.py RUN_ID.onnx          # writes RUN_ID-int8.onnx
python3.11 submit.py RUN_ID-int8.onnx
```
Post-training static quantization with onnxruntime: weights and activations become 8-bit integers (one scale
per filter for the weights), the ranges of the activations are measured on 500 training images
(`--calibration`). No training. The script prints the size and the test accuracy of both files. The quantized
file keeps a float32 input in [0, 1]: the benchmark accepts it.

To explore:

| Argument | Effect |
|---|---|
| `--bits 4` | weights on 2 to 8 bits (writes `RUN_ID-int4.onnx`). Below 8, the weights are rounded to fewer levels but still stored and computed on 8 bits: the accuracy is the one of a 4-bit network, the latency the one of the 8-bit file. The size "if stored on 4 bits" is printed |
| `--keep_first_last` | with `--bits`: the first convolution and the dense layer stay on 8 bits |
| `--per_tensor` | one scale per layer for the weights instead of one per filter |
| `--method` | how the range of the activations is chosen: `minmax` (default), `percentile`, `entropy` |
| `--calibration 100`, `--seed` | number and choice of the calibration images |

The worksheets of the second day (one per technique: question, starting commands, reference measurements,
paths to explore) are in `tp/jour2/` and on the course page.

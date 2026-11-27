# Fast track: Efficient Deep Learning

First, join the discord server for this fast track: https://discord.gg/KF5CEhx8

## 1. Train a ResNet-18 model on CIFAR-10 dataset.

Install necessary libraries:
```bash
pip install torchinfo wandb onnx onnx-simplifier
```

Create a Weights & Biases account to track your experiments.
Go to https://wandb.ai/site and sign up.
Then login via terminal:
```bash
export PATH=$PATH:/net/netud/s/YOUR_USERNAME/.local/bin
wandb login
```
Your API key can be found in your W&B account settings.

Once it's done, communicate your email to the professor to join the class team.

Your PATH variable should include the path to your local bin directory. You can add it to your `~/.bashrc` file:
```bash
export PATH=$PATH:/net/netud/s/YOUR_USERNAME/.local/bin
```

Launch the training script:
```bash
python main.py
```

## 2. Introductory course on Deep Learning

The folder `efficient-deep-learning` contains all of the materials for the full course "Efficient Deep Learning".
We are going to go through only a subset of the materials during this fast track.
Starting with `intro.pdf`, which contains an overview of the course and `course1.pdf`, which covers the basics of deep learning.

The content of the course is very close to the one presented earlier in https://gbourmaud.github.io/files/intro_deep_learning/cours/Cours_2025_2026_DL_1.pdf

We will see again with a new presentation, and will complete with a quizz destined to see neural networks under a different angle, their complexity: what are the number of parameters and the number of operations involved in each layer of a neural network during inference.

Join the wooclap for this course: https://app.wooclap.com/join/EDLENSEIRB

## 3. Create a ResNet-12 model

Your task is modify the files (`resnet.py`, `main.py`) to implement a new ResNet-12 model.
The reference implementation is readable as an onnx file: `resnet12-ref.onnx`.
You can visualize the onnx files using Netron: https://netron.app

The provided `main.py` also export the trained model as an onnx file: `trained-model.onnx`.

You should aim to have the same architecture in the exported onnx (`trained-model.onnx`) as in the reference onnx (`resnet12-ref.onnx`).

## 4. Course 2: Data Augmentation and Regularization

The document `efficient-deep-learning/course2.pdf` contains the materials for the second course on Data Augmentation and Regularization.

## 5. Application: Cutmix

In the `main.py`, Mixup is already implemented.
You will implement Cutmix as an additional data augmentation technique.
Add it using the `v2.CutMix` class from the `torch-vision-extensions` library.
Visualize the input images after applying Cutmix to verify your implementation and compare the results with Mixup.

## EXP

The goal of the class (as a team) is to find the best tradeoff #params vs accuracy on CIFAR-10 dataset.
You will launch experiments during the night. Organize yourselves to explore different hyperparameters (learning rate, batch size, weight decay, model depth/width, data augmentation techniques, etc.). And monitor with Weights & Biases.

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

1. Export your trained checkpoint to ONNX (use the architecture arguments of your training run):
   ```bash
   python export_onnx.py YOUR_RUN_ID.pt --depth 14 --width 64 -o my-model.onnx
   ```
   If you changed `resnet.py` or the way the model is built, adapt `build_model()` in `export_onnx.py`, or call
   `export_onnx.export(model, "my-model.onnx")` at the end of your own training script.

2. Submit it, with the address and the class code given by the teacher:
   ```bash
   export EFFDL_SERVER=ADDRESS_GIVEN_IN_CLASS
   python submit.py my-model.onnx --group YOUR_GROUP --code CLASS_CODE
   ```
   You can also upload the file from the leaderboard web page.

3. Read the leaderboard at the same address. Click on your group to see the details of a submission.

Rules of the measurement:

* Input: float32 images in [0, 1], shape (N, 3, 32, 32), **not normalized**. If you normalize your inputs for
  training, put the normalization inside the model.
* Output: logits of shape (N, 10).
* One self-contained file, 64 MB at most. `submit.py` packs a separate `.data` weight file if there is one.
* A model is ranked when its accuracy reaches 90 %. Ranked models are sorted by latency.

Things to try: does a model with fewer parameters always run faster? What do grouped or depthwise convolutions
change on the board? Does a pruned model (many zero weights) run faster? Look at the "where the time goes" table.

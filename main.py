"""Train a ResNet on CIFAR-10, send the run to the results page of the class, export it to ONNX.

First run (the class code is remembered afterwards; your group is the name of your machine):
    python3.11 main.py --code CLASS_CODE

Then:
    python3.11 main.py                                    (ResNet-8, widths 16-32-64)
    python3.11 main.py --blocks 2 2 2 --widths 64         (ResNet-14, widths 64-128-256)
    python3.11 main.py --blocks 2 2 2 --widths 64 --separable --note "separable, same recipe"

Start from a checkpoint (fine-tuning), or learn from a bigger network (knowledge distillation):
    python3.11 main.py --init RUN_ID.pt --epochs 5 -lr 0.01
    python3.11 main.py --teacher RUN_ID.pt --temperature 4 --alpha 0.9

The training loop is in train(): prune.py uses it too.

Every run sends its configuration, its curves, its command line and its ONNX file to the
results page: the whole class (and the teacher) can read them and start again from any run.
"""
import argparse
import os
import random
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchinfo
from torch.utils.data import DataLoader, default_collate
from torchvision import datasets
from torchvision.transforms import v2

import suivi_client
from export_onnx import export
from resnet import add_model_args, build_model, load_model

mixup = v2.MixUp(num_classes=10)


def mixup_collate_fn(batch):
    return mixup(*default_collate(batch))


def show_batch(images):
    """Display the first 8 images of a batch (to check a data augmentation), then stop."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for idx, ax in enumerate(axes.flatten()):
        ax.imshow(images[idx].cpu().permute(1, 2, 0))
        ax.axis("off")
    plt.tight_layout()
    plt.show()
    sys.exit()


def set_seed(seed):
    """Same initial weights and same order of the images for a given seed (None: different at every run).
    Two runs with the same seed still differ slightly: some GPU operations are not deterministic."""
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)


def data_loaders(args):
    """CIFAR-10: training images are augmented, test images are not."""
    train_tf = v2.Compose([
        v2.PILToTensor(),
        v2.RandomHorizontalFlip(),
        v2.RandomCrop(32, padding=4),
        v2.ToDtype(torch.float32, scale=True),
    ])
    test_tf = v2.Compose([
        v2.PILToTensor(),
        v2.ToDtype(torch.float32, scale=True),
    ])
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")
    # Copy of the official archive on GitHub (same file, same MD5): much faster than the original server.
    datasets.CIFAR10.url = "https://github.com/bonben/fast-efficient-deep-learning/releases/download/cifar10/cifar-10-python.tar.gz"
    train_data = datasets.CIFAR10(data_path, train=True, download=True, transform=train_tf)
    test_data = datasets.CIFAR10(data_path, train=False, download=True, transform=test_tf)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                              collate_fn=mixup_collate_fn if args.mixup else default_collate)
    test_loader = DataLoader(test_data, batch_size=500, shuffle=False, num_workers=args.workers)
    return train_loader, test_loader


def evaluate(model, loader, device):
    """Loss and accuracy of the model on a data loader."""
    model.eval()
    correct, total, loss = 0, 0, 0.0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss += F.cross_entropy(outputs, labels).item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return loss / len(loader), correct / total


def distillation_loss(outputs, teacher_outputs, labels, temperature, alpha):
    """Knowledge distillation (Hinton et al., 2015): the student imitates the outputs of the teacher,
    softened by the temperature, and still learns the true labels.

        alpha * T^2 * KL(teacher_T || student_T) + (1 - alpha) * cross-entropy(student, labels)
    """
    soft = F.kl_div(F.log_softmax(outputs / temperature, dim=1), F.softmax(teacher_outputs / temperature, dim=1),
                    reduction="batchmean") * temperature ** 2
    return alpha * soft + (1 - alpha) * F.cross_entropy(outputs, labels)


def training_config(args):
    """The hyperparameters of the training, sent to the results page with the architecture."""
    config = dict(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
                  momentum=args.momentum, weight_decay=args.weight_decay, mixup=args.mixup)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.init:
        config["init"] = os.path.basename(args.init)
    if args.teacher:
        config.update(teacher=os.path.basename(args.teacher), temperature=args.temperature, alpha=args.alpha)
    return config


def train(model, train_loader, test_loader, args, run=None, teacher=None):
    """Train `model` for args.epochs epochs (SGD, cosine learning rate) and return its test accuracy
    after the last epoch. With a teacher, the loss is the distillation loss. `run` receives the curves."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    if teacher is not None:
        teacher = teacher.to(device).eval()  # frozen: never trained, BatchNorm in inference mode
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.learning_rate, momentum=args.momentum,
                          weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    accuracy = None
    for epoch in range(args.epochs):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for i, (images, labels) in enumerate(train_loader):
            if getattr(args, "show_batch", False) and i == 0:
                show_batch(images)
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            if teacher is None:
                loss = criterion(outputs, labels)
            else:
                with torch.no_grad():
                    teacher_outputs = teacher(images)
                loss = distillation_loss(outputs, teacher_outputs, labels, args.temperature, args.alpha)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            targets = labels.argmax(1) if labels.dim() > 1 else labels  # MixUp gives mixed labels
            train_correct += (outputs.argmax(1) == targets).sum().item()
            train_total += labels.size(0)
        train_loss /= len(train_loader)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        test_loss, accuracy = evaluate(model, test_loader, device)
        if run is not None:
            run.epoch(epoch, train_loss=train_loss, test_loss=test_loss, train_accuracy=train_correct / train_total,
                      test_accuracy=accuracy, lr=lr)
        print(f"Epoch: {epoch}, Train Loss: {train_loss:.3f}, Test Loss: {test_loss:.3f}, Test Accuracy: {accuracy:.4f}")

    if accuracy is None:  # no epoch: the model as it is
        accuracy = evaluate(model, test_loader, device)[1]
    return accuracy


def save(model, run, accuracy, args):
    """Write the checkpoint and the ONNX file of a run, send the final accuracy and the ONNX file."""
    os.makedirs(args.chkpt_path, exist_ok=True)
    checkpoint = os.path.join(args.chkpt_path, run.id + ".pt")
    onnx_file = os.path.join(args.chkpt_path, run.id + ".onnx")
    torch.save({"config": model.config, "state_dict": model.state_dict()}, checkpoint)
    export(model, onnx_file)
    run.finish(accuracy, onnx_file)
    print(f"Saved {checkpoint} and {onnx_file}. Measure it on the Raspberry Pi with:\n"
          f"  python3.11 submit.py {onnx_file}")


def main(args):
    set_seed(args.seed)
    # The architecture is defined in resnet.py, from --blocks, --widths, --groups and --separable,
    # or read from the checkpoint given to --init (then the training starts from its weights).
    model = load_model(args.init, args) if args.init else build_model(args)
    summary = torchinfo.summary(model, input_size=(1, 3, 32, 32), verbose=0)
    print(f"{summary.total_params:,} parameters, {summary.total_mult_adds:,} mult-adds per image")

    if args.export_only:  # look at the architecture in Netron without training
        export(model, "architecture.onnx")
        return

    train_loader, test_loader = data_loaders(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = None
    if args.teacher:
        teacher = load_model(args.teacher).to(device)
        print(f"Teacher {args.teacher}: {sum(p.numel() for p in teacher.parameters()):,} parameters, "
              f"test accuracy {evaluate(teacher, test_loader, device)[1]:.4f}")

    group, code = suivi_client.identity(args.group, args.code)
    config = dict(model.config, **training_config(args))
    run = suivi_client.Run(group, code, config, summary.total_params, summary.total_mult_adds, args.note)

    # The result of a run is the accuracy of the LAST epoch, not the best one.
    accuracy = train(model, train_loader, test_loader, args, run, teacher)
    save(model, run, accuracy, args)


def add_training_args(parser, epochs=30, learning_rate=0.1):
    """Arguments shared by main.py and prune.py (which fine-tunes with fewer epochs and a smaller learning rate)."""
    parser.add_argument("--group", type=str, help="Group name, remembered (default: the name of the machine of the first run)")
    parser.add_argument("--code", type=str, help="Class code given by the teacher (asked once, then remembered)")
    parser.add_argument("--note", type=str, default="", help="What this run tests, shown on the results page")
    parser.add_argument("-b", "--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("-e", "--epochs", type=int, default=epochs, help="Number of training epochs")
    parser.add_argument("-lr", "--lr", "--learning_rate", dest="learning_rate", type=float, default=learning_rate,
                        help="Learning rate")
    parser.add_argument("-m", "--momentum", type=float, default=0.9, help="Momentum")
    parser.add_argument("-wd", "--weight_decay", type=float, default=5e-4, help="Weight decay")
    parser.add_argument("--mixup", action="store_true", help="Use MixUp data augmentation")
    parser.add_argument("--seed", type=int, help="Random seed (default: a different one at every run)")
    parser.add_argument("--teacher", type=str, help="Checkpoint of a trained network to imitate (knowledge distillation)")
    parser.add_argument("--temperature", type=float, default=4.0, help="Distillation: temperature of the softmax")
    parser.add_argument("--alpha", type=float, default=0.9,
                        help="Distillation: weight of the teacher in the loss (the true labels weigh 1 - alpha)")
    parser.add_argument("--workers", type=int, default=8, help="Data loading processes")
    parser.add_argument("--chkpt_path", type=str, default="./", help="Where checkpoints and ONNX files are written")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_training_args(parser)
    add_model_args(parser)
    parser.add_argument("--init", type=str, help="Checkpoint to start from (its architecture replaces --blocks, --widths, ...)")
    parser.add_argument("--show_batch", action="store_true", help="Display the first training batch and stop")
    parser.add_argument("--export_only", action="store_true", help="Write architecture.onnx and stop")
    main(parser.parse_args())

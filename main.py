"""Train a ResNet on CIFAR-10, send the run to the results page of the class, export it to ONNX.

First run (the class code is remembered afterwards; your group is the name of your machine):
    python3.11 main.py --code CLASS_CODE

Then:
    python3.11 main.py                                    (ResNet-8, widths 16-32-64)
    python3.11 main.py --blocks 2 2 2 --widths 64         (ResNet-14, widths 64-128-256)
    python3.11 main.py --blocks 2 2 2 --widths 64 --separable --note "separable, same recipe"

Every run sends its configuration, its curves, its command line and its ONNX file to the
results page: the whole class (and the teacher) can read them and start again from any run.
"""
import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim
import torchinfo
from torch.utils.data import DataLoader, default_collate
from torchvision import datasets
from torchvision.transforms import v2

import suivi_client
from export_onnx import export
from resnet import add_model_args, build_model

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


def main(args):
    # The architecture is defined in resnet.py, from --blocks, --widths, --groups and --separable.
    model = build_model(args)
    summary = torchinfo.summary(model, input_size=(1, 3, 32, 32), verbose=0)
    print(f"{summary.total_params:,} parameters, {summary.total_mult_adds:,} mult-adds per image")

    if args.export_only:  # look at the architecture in Netron without training
        export(model, "architecture.onnx")
        return

    # Training images are augmented, test images are not.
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
    train_data = datasets.CIFAR10(data_path, train=True, download=True, transform=train_tf)
    test_data = datasets.CIFAR10(data_path, train=False, download=True, transform=test_tf)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                              collate_fn=mixup_collate_fn if args.mixup else default_collate)
    test_loader = DataLoader(test_data, batch_size=500, shuffle=False, num_workers=args.workers)

    group, code = suivi_client.identity(args.group, args.code)
    config = dict(model.config, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
                  momentum=args.momentum, weight_decay=args.weight_decay, mixup=args.mixup)
    run = suivi_client.Run(group, code, config, summary.total_params, summary.total_mult_adds, args.note)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.learning_rate, momentum=args.momentum,
                          weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    for epoch in range(args.epochs):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for i, (images, labels) in enumerate(train_loader):
            if args.show_batch and i == 0:
                show_batch(images)
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            targets = labels.argmax(1) if labels.dim() > 1 else labels  # MixUp gives mixed labels
            train_correct += (outputs.argmax(1) == targets).sum().item()
            train_total += labels.size(0)
        train_loss /= len(train_loader)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        model.eval()
        correct, total, test_loss = 0, 0, 0.0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                test_loss += criterion(outputs, labels).item()
                correct += (outputs.argmax(1) == labels).sum().item()
                total += labels.size(0)
        test_loss /= len(test_loader)
        accuracy = correct / total
        run.epoch(epoch, train_loss=train_loss, test_loss=test_loss, train_accuracy=train_correct / train_total,
                  test_accuracy=accuracy, lr=lr)
        print(f"Epoch: {epoch}, Train Loss: {train_loss:.3f}, Test Loss: {test_loss:.3f}, Test Accuracy: {accuracy:.4f}")

    # The result of a run is the accuracy of the LAST epoch, not the best one.
    checkpoint = os.path.join(args.chkpt_path, run.id + ".pt")
    onnx_file = os.path.join(args.chkpt_path, run.id + ".onnx")
    torch.save({"config": model.config, "state_dict": model.state_dict()}, checkpoint)
    export(model, onnx_file)
    run.finish(accuracy, onnx_file)
    print(f"Saved {checkpoint} and {onnx_file}. Measure it on the Raspberry Pi with:\n"
          f"  python3.11 submit.py {onnx_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--group", type=str, help="Group name, remembered (default: the name of the machine of the first run)")
    parser.add_argument("--code", type=str, help="Class code given by the teacher (asked once, then remembered)")
    parser.add_argument("--note", type=str, default="", help="What this run tests, shown on the results page")
    parser.add_argument("-b", "--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("-e", "--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("-lr", "--learning_rate", type=float, default=0.1, help="Learning rate")
    parser.add_argument("-m", "--momentum", type=float, default=0.9, help="Momentum")
    parser.add_argument("-wd", "--weight_decay", type=float, default=5e-4, help="Weight decay")
    parser.add_argument("--mixup", action="store_true", help="Use MixUp data augmentation")
    add_model_args(parser)
    parser.add_argument("--workers", type=int, default=8, help="Data loading processes")
    parser.add_argument("--show_batch", action="store_true", help="Display the first training batch and stop")
    parser.add_argument("--export_only", action="store_true", help="Write architecture.onnx and stop")
    parser.add_argument("--chkpt_path", type=str, default="./", help="Where checkpoints and ONNX files are written")
    main(parser.parse_args())

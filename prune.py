"""Prune a trained network, fine-tune it, send the run to the results page, export it to ONNX.

Unstructured pruning: the weights of smallest absolute value are set to zero, over the whole network.
The architecture does not change: the tensors keep their shape and contain zeros.
    python3.11 prune.py RUN_ID.pt --amount 0.8

Structured pruning: whole filters are removed. In each residual block, the filters of the first
convolution with the smallest L1 norm are removed (with their BatchNorm and the matching input of
the second convolution). The shortcuts are not touched. The network becomes really smaller.
    python3.11 prune.py RUN_ID.pt --amount 0.5 --structured --epochs 10

--amount is the fraction removed. The fine-tuning uses the training loop of main.py (same arguments).

To explore:
    --steps 4            reach --amount in 4 steps, each followed by a fine-tuning of epochs / 4 epochs
    --criterion random   remove weights or filters at random instead of the smallest ones (a control)
    --local              the same fraction in every layer instead of a ranking over the whole network
    --sensitivity        prune one layer at a time, without fine-tuning, and print the accuracy of each
"""
import argparse

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torchinfo

import suivi_client
from main import add_training_args, data_loaders, evaluate, save, set_seed, train, training_config
from resnet import ResNet, load_model


def prunable(model):
    """The weights concerned by unstructured pruning: all the convolutions and the dense layer."""
    return [(m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def count_weights(model):
    """Number of prunable weights and how many of them are not zero."""
    weights = [getattr(m, name) for m, name in prunable(model)]
    return sum(w.numel() for w in weights), sum(int(torch.count_nonzero(w)) for w in weights)


def prune_unstructured(model, amount, criterion="l1", local=False):
    """Mask the fraction `amount` of the weights that are not masked yet: those of smallest absolute
    value (or random ones), ranked over the whole network (or layer by layer with `local`).
    Each layer keeps its weights in weight_orig and gets a mask of 0 and 1: weight = weight_orig * mask.
    The masked weights stay at zero during the fine-tuning."""
    method = prune.L1Unstructured if criterion == "l1" else prune.RandomUnstructured
    if local:
        for module, name in prunable(model):
            method.apply(module, name, amount=amount)
    else:
        prune.global_unstructured(prunable(model), pruning_method=method, amount=amount)


def make_permanent(model):
    """Remove the masks: the zeros are written in the weights (to do before saving)."""
    for module, name in prunable(model):
        if prune.is_pruned(module):
            prune.remove(module, name)


def prune_structured(model, amount, criterion="l1"):
    """A new, narrower network: in each block, the fraction `amount` of the filters of the first
    convolution is removed (smallest L1 norms, or random ones), the weights of the remaining filters are copied."""
    state = model.state_dict()
    inner = []
    for i, block in enumerate(model.blocks):  # the kind of convolution may differ from one stage to the next
        prefix = f"blocks.{i}."
        separable = isinstance(block.conv1, nn.Sequential)
        if not separable and block.conv1.groups != 1:
            raise SystemExit("Structured pruning is not implemented for grouped convolutions (--groups > 1).")
        # Separable block: conv1 is (depthwise, 1x1) and the filters that produce the inner
        # feature maps are those of the 1x1 convolution; conv2 is (depthwise, 1x1) too.
        first = prefix + ("conv1.1.weight" if separable else "conv1.weight")
        norms = state[first].abs().sum(dim=(1, 2, 3))  # L1 norm of each filter
        if criterion == "random":
            norms = torch.rand_like(norms)
        n_keep = max(1, round(len(norms) * (1 - amount)))
        keep = norms.argsort(descending=True)[:n_keep].sort().values
        inner.append(n_keep)

        state[first] = state[first][keep]                    # outputs of the first convolution
        for name in ("weight", "bias", "running_mean", "running_var"):
            state[prefix + "bn1." + name] = state[prefix + "bn1." + name][keep]
        if separable:
            state[prefix + "conv2.0.weight"] = state[prefix + "conv2.0.weight"][keep]        # depthwise: one kernel per feature map
            state[prefix + "conv2.1.weight"] = state[prefix + "conv2.1.weight"][:, keep]     # inputs of the 1x1 convolution
        else:
            state[prefix + "conv2.weight"] = state[prefix + "conv2.weight"][:, keep]         # inputs of the second convolution
    smaller = ResNet(**dict(model.config, inner=inner))
    smaller.load_state_dict(state)
    return smaller


def sensitivity(model, amount, criterion, test_loader, device):
    """Prune one layer at a time (the others stay intact), without fine-tuning: which layers matter?"""
    state = {k: v.clone() for k, v in model.state_dict().items()}
    names = {m: n for n, m in model.named_modules()}
    print(f"{'layer':<24}{'weights':>10}{'test accuracy':>16}   ({100 * amount:.0f} % of this layer removed)")
    for module, name in prunable(model):
        prune_unstructured_layer(module, name, amount, criterion)
        acc = evaluate(model, test_loader, device)[1]
        print(f"{names[module]:<24}{module.weight.numel():>10,}{100 * acc:>14.2f} %")
        prune.remove(module, name)
        model.load_state_dict(state)


def prune_unstructured_layer(module, name, amount, criterion="l1"):
    (prune.L1Unstructured if criterion == "l1" else prune.RandomUnstructured).apply(module, name, amount=amount)


class Shifted:
    """The run of a step of a pruning in several steps: its epochs follow those of the previous steps."""

    def __init__(self, run, first_epoch):
        self.run, self.first_epoch = run, first_epoch

    def epoch(self, epoch, **metrics):
        self.run.epoch(self.first_epoch + epoch, **metrics)


def main(args):
    set_seed(args.seed)
    model = load_model(args.checkpoint)
    train_loader, test_loader = data_loaders(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    before = torchinfo.summary(model, input_size=(1, 3, 32, 32), verbose=0)
    print(f"Before pruning: {before.total_params:,} parameters, {before.total_mult_adds:,} mult-adds per image, "
          f"test accuracy {evaluate(model.to(device), test_loader, device)[1]:.4f}")
    if args.sensitivity:
        return sensitivity(model, args.amount, args.criterion, test_loader, device)

    # In several steps, each step removes the same fraction of what remains: after all of them, --amount is removed.
    step_amount = 1 - (1 - args.amount) ** (1 / args.steps)
    step_epochs = [args.epochs // args.steps + (i < args.epochs % args.steps) for i in range(args.steps)]
    teacher = load_model(args.teacher) if args.teacher else None
    config = dict(amount=args.amount, pruning="structured" if args.structured else "unstructured")
    for option, default in (("steps", 1), ("criterion", "l1"), ("local", False)):
        if getattr(args, option) != default:  # only what differs from the usual pruning
            config[option] = getattr(args, option)

    done = 0  # epochs of the previous steps
    for step in range(args.steps):
        if args.structured:
            model = prune_structured(model.cpu(), step_amount, args.criterion)
            summary = torchinfo.summary(model, input_size=(1, 3, 32, 32), verbose=0)
            params, mac = summary.total_params, summary.total_mult_adds
            print(f"Step {step + 1}/{args.steps}, structured pruning: {params:,} parameters, {mac:,} mult-adds "
                  f"per image, inner feature maps of the blocks: {model.config['inner']}")
        else:
            prune_unstructured(model, step_amount, args.criterion, args.local)
            params, mac = before.total_params, before.total_mult_adds  # same tensors, with zeros inside
            total, nonzero = count_weights(model)
            print(f"Step {step + 1}/{args.steps}, unstructured pruning: {nonzero:,} non-zero weights out of "
                  f"{total:,} in the convolutions and the dense layer ({100 * nonzero / total:.1f} %)")
        after = evaluate(model.to(device), test_loader, device)[1]
        print(f"Test accuracy after pruning, before fine-tuning: {after:.4f}")
        if step < args.steps - 1:  # intermediate steps are trained without being sent: the run is the final network
            args.epochs = step_epochs[step]
            train(model, train_loader, test_loader, args, teacher=teacher)
            done += step_epochs[step]
    config["accuracy_after_pruning"] = after
    if not args.structured:
        config.update(prunable_weights=total, nonzero_weights=nonzero)

    args.epochs = sum(step_epochs)  # recorded in the configuration of the run
    group, code = suivi_client.identity(args.group, args.code)
    config = {**model.config, **training_config(args), **config}
    run = suivi_client.Run(group, code, config, params, mac, args.note)
    args.epochs = step_epochs[-1]
    accuracy = train(model, train_loader, test_loader, args, Shifted(run, done), teacher)
    if not args.structured:
        make_permanent(model)
        total, nonzero = count_weights(model)
        print(f"Remaining weights: {nonzero:,} non-zero out of {total:,}")
    print(f"Test accuracy after fine-tuning: {accuracy:.4f}")
    save(model, run, accuracy, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("checkpoint", help="Checkpoint written by main.py or prune.py (.pt)")
    parser.add_argument("--amount", type=float, default=0.5,
                        help="Fraction removed: of the weights, or of the filters of each block with --structured")
    parser.add_argument("--structured", action="store_true",
                        help="Remove whole filters (first convolution of each block) instead of single weights")
    parser.add_argument("--steps", type=int, default=1,
                        help="Reach --amount in several steps, the epochs of the fine-tuning being shared between them")
    parser.add_argument("--criterion", choices=["l1", "random"], default="l1",
                        help="What is removed: the smallest weights or filters (L1 norm), or random ones")
    parser.add_argument("--local", action="store_true",
                        help="Unstructured pruning: the same fraction in every layer instead of a ranking over the whole network")
    parser.add_argument("--sensitivity", action="store_true",
                        help="Prune one layer at a time, without fine-tuning, print the accuracy of each, and stop")
    add_training_args(parser, epochs=5, learning_rate=0.01)  # fine-tuning: few epochs, small learning rate
    args = parser.parse_args()
    args.init = args.checkpoint  # recorded in the configuration of the run
    if not 0 <= args.amount < 1:
        parser.error("--amount is a fraction between 0 and 1 (0.8 removes 80 %)")
    if args.steps < 1:
        parser.error("--steps is at least 1")
    main(args)

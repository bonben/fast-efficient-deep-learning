"""Prune a trained network, fine-tune it, send the run to the results page, export it to ONNX.

Unstructured pruning: the weights of smallest absolute value are set to zero, over the whole network.
The architecture does not change: the tensors keep their shape and contain zeros.
    python3.11 prune.py RUN_ID.pt --amount 0.8

Structured pruning: whole filters are removed. In each residual block, the filters of the first
convolution with the smallest L1 norm are removed (with their BatchNorm and the matching input of
the second convolution). The shortcuts are not touched. The network becomes really smaller.
    python3.11 prune.py RUN_ID.pt --amount 0.5 --structured --epochs 10

--amount is the fraction removed. The fine-tuning uses the training loop of main.py (same arguments).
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


def prune_unstructured(model, amount):
    """Mask the fraction `amount` of the weights with the smallest absolute value, over the whole network.
    Each layer keeps its weights in weight_orig and gets a mask of 0 and 1: weight = weight_orig * mask.
    The masked weights stay at zero during the fine-tuning."""
    prune.global_unstructured(prunable(model), pruning_method=prune.L1Unstructured, amount=amount)


def make_permanent(model):
    """Remove the masks: the zeros are written in the weights (to do before saving)."""
    for module, name in prunable(model):
        if prune.is_pruned(module):
            prune.remove(module, name)


def prune_structured(model, amount):
    """A new, narrower network: in each block, the fraction `amount` of the filters of the first
    convolution is removed (smallest L1 norms), the weights of the remaining filters are copied."""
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


def main(args):
    set_seed(args.seed)
    model = load_model(args.checkpoint)
    train_loader, test_loader = data_loaders(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    before = torchinfo.summary(model, input_size=(1, 3, 32, 32), verbose=0)
    print(f"Before pruning: {before.total_params:,} parameters, {before.total_mult_adds:,} mult-adds per image, "
          f"test accuracy {evaluate(model.to(device), test_loader, device)[1]:.4f}")

    config = dict(amount=args.amount)
    if args.structured:
        model = prune_structured(model.cpu(), args.amount)
        summary = torchinfo.summary(model, input_size=(1, 3, 32, 32), verbose=0)
        params, mac = summary.total_params, summary.total_mult_adds
        config["pruning"] = "structured"
        print(f"After structured pruning: {params:,} parameters, {mac:,} mult-adds per image, "
              f"inner feature maps of the blocks: {model.config['inner']}")
    else:
        prune_unstructured(model, args.amount)
        params, mac = before.total_params, before.total_mult_adds  # same tensors, with zeros inside
        total, nonzero = count_weights(model)
        config.update(pruning="unstructured", prunable_weights=total, nonzero_weights=nonzero)
        print(f"After unstructured pruning: {nonzero:,} non-zero weights out of {total:,} "
              f"in the convolutions and the dense layer ({100 * nonzero / total:.1f} %)")
    config["accuracy_after_pruning"] = evaluate(model.to(device), test_loader, device)[1]
    print(f"Test accuracy after pruning, before fine-tuning: {config['accuracy_after_pruning']:.4f}")

    teacher = load_model(args.teacher) if args.teacher else None
    group, code = suivi_client.identity(args.group, args.code)
    config = {**model.config, **training_config(args), **config}
    run = suivi_client.Run(group, code, config, params, mac, args.note)
    accuracy = train(model, train_loader, test_loader, args, run, teacher)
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
    add_training_args(parser, epochs=5, learning_rate=0.01)  # fine-tuning: few epochs, small learning rate
    args = parser.parse_args()
    args.init = args.checkpoint  # recorded in the configuration of the run
    if not 0 <= args.amount < 1:
        parser.error("--amount is a fraction between 0 and 1 (0.8 removes 80 %)")
    main(args)

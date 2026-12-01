"""Class score of the collective challenge (day 1), from the number of parameters.

    python3.11 grading.py 78042

The score only counts for a network that reaches 90 % on the CIFAR-10 test set (last epoch).
Log scale: 0/20 for the ResNet-14 of width 64 given with the course, 18/20 for the reference
network of 25,322 parameters, 20/20 below about 15,000 parameters.
"""
import argparse
import math

BASE_PARAMS = 2_775_434  # ResNet-14, width 64 (--blocks 2 2 2 --widths 64): 0/20
REFERENCE_PARAMS = 25_322  # reference network at 90 %: 18/20


def score(params):
    s = 18 * math.log(BASE_PARAMS / params) / math.log(BASE_PARAMS / REFERENCE_PARAMS)
    return max(0.0, min(20.0, s))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("params", type=int, help="Number of parameters of the network")
    args = parser.parse_args()
    print(f"{args.params:,} parameters: {score(args.params):.1f}/20 (only if the test accuracy is at least 90 %)")

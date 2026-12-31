"""Shared command-line arguments."""

import argparse


def add_wall_overflow_arg(parser, *, watch=False):
    parser.add_argument(
        "--ai-capital-wall-overflow-cap",
        action="store_true",
        help=(
            "Require a training log with the AI capital wall overflow cap enabled"
            if watch
            else "Limit production carried into AI capital walls to one turn"
        ),
    )


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n

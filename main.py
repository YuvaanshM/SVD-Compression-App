#!/usr/bin/env python3
from __future__ import annotations

import argparse

import utils


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gray",
        action="store_true",
        help="Use grayscale (2D) SVD instead of RGB per-channel (default: RGB).",
    )
    args = parser.parse_args()

    pil_img = utils.load_pil_for_startup()
    pil_img = utils.pil_resize_for_memory(pil_img)
    use_rgb = not args.gray
    if use_rgb:
        A = utils.image_to_array_rgb(pil_img)
    else:
        A = utils.image_to_array_gray(pil_img)

    utils.run_interactive_viewer(A, use_rgb)


if __name__ == "__main__":
    main()

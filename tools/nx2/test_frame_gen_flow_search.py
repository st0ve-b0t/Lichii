#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Check one level of Lichii Optical Flow's block search on Vulkan, including lavapipe.

Needs the same tools and Python packages as test_frame_gen_shaders.py.
--shader <file> runs the checks against another version of frame_gen_flow_search.comp.
"""

import argparse
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from vulkan import (VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16G16_SFLOAT,
                    VK_FORMAT_R16G16B16A16_SFLOAT)

from test_frame_gen_shaders import VulkanTest

W, H = 128, 32


def search(vk, shader, previous, motion, coarse):
    """Offsets point from the current frame to the previous one, in this level's pixels."""
    previous = np.broadcast_to(previous, (H, W)).astype(np.float16)[:, :, None]
    current = np.roll(previous, -motion, axis=1)
    field = np.full((H // 2, W // 2, 2), (coarse / 2, 0), np.float16)
    inputs = [vk.image(np.ascontiguousarray(data), fmt)
              for data, fmt in ((current, VK_FORMAT_R16_SFLOAT), (previous, VK_FORMAT_R16_SFLOAT),
                                (field, VK_FORMAT_R16G16_SFLOAT))]
    # Motion, and how far it is to be trusted.
    output = vk.image(np.zeros((H, W, 4), np.float16), VK_FORMAT_R16G16B16A16_SFLOAT)
    # The push constants are integers: size, radius, has_coarse, subpixel, check_reverse.
    constants = struct.unpack("6f", struct.pack("6i", W, H, 1, 1, 0, -1))
    # The reverse motion is only read at the coarsest level.
    found = vk.dispatch(shader, inputs, output, constants, more_inputs=[inputs[2]])
    return found[8:-8, 40:-40, :2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shader", type=Path, default=Path(__file__).resolve().parents[2] /
                        "src/video_core/host_shaders/frame_gen_flow_search.comp")
    args = parser.parse_args()

    random = np.random.default_rng(1)
    noise = random.random((H, W)) * 0.4
    # The same 16 pixel step again and again, each a little different, so a neighbour almost matches.
    steps = np.tile(noise[:, :16], W // 16) + random.random((H, W)) * 0.012
    checks = (
        ("slow steps, coarser level one step off", steps, 1, 16),
        ("still steps, coarser level one step off", steps, 0, 16),
        ("fast motion, coarser level right", noise, 24, 24),
        ("fast motion, coarser level one pixel off", noise, 25, 24),
        ("flat area follows the coarser level", np.full(W, 0.5), 24, 24),
    )
    failed = 0
    with tempfile.TemporaryDirectory() as directory:
        binary = Path(directory) / "search.spv"
        subprocess.run(["glslangValidator", "-V", str(args.shader), "-o", str(binary)], check=True)
        vk = VulkanTest()
        try:
            for name, previous, motion, coarse in checks:
                found = search(vk, binary, previous, motion, coarse)
                right = np.all(found == (motion, 0), axis=2).mean()
                failed += right != 1
                print(f"{'PASS' if right == 1 else 'FAIL'} {name}: "
                      f"{right:.0%} of the pixels found {motion}")
        finally:
            vk.close()
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()

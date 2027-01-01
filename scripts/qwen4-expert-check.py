"""Check staged P2 indexing against a scalar, unpacked two-plane oracle."""

import random


def check():
    rng = random.Random(306)
    checked = 0
    for width, rows, stride in [(2048, 1024, 0), (512, 2048, 512)]:
        tiles = width // 256
        slots = [7, 0, 4, 2, 6, 1, 5, 3]
        activation = [rng.randrange(-9, 10) for _ in range(width * len(slots))]
        for warps in (2, 4, 8, 16):
            for block in range(0, rows * len(slots), warps):
                slot = block // rows
                for lane in range(warps):
                    assert (block + lane) // rows == slot
                    assert block % rows + lane == (block + lane) % rows
            for slot, expert in enumerate(slots):
                for local in (0, warps - 1, rows - 1):
                    block = (slot * rows + local) // warps
                    start = block * warps
                    owner = start // rows
                    address = slots[owner] * rows + start % rows + local % warps
                    assert address == expert * rows + local
                    x = activation[owner * stride : owner * stride + width]
                    scales = [rng.randrange(1, 17) for _ in range(tiles * 4)]
                    weights = [rng.randrange(-1, 2) for _ in range(2 * width)]
                    expected = 0
                    stream = []
                    for plane in range(2 * tiles):
                        trits = weights[plane * 256 : (plane + 1) * 256]
                        for col, trit in enumerate(trits):
                            expected += (
                                trit * scales[2 * plane + col // 128]
                                * activation[slot * stride + plane // 2 * 256 + col]
                            )
                        # Poison padding to catch any dependence on its values.
                        trits.extend([1] * 4)
                        for i in range(0, 260, 5):
                            stream.append(sum((trits[i + j] + 1) * 3**j for j in range(5)))
                    actual = 0
                    for lane in range(32):
                        for i in range(lane, tiles * 26, 32):
                            plane, word = divmod(i, 13)
                            offset = plane // 2 * 256 + word * 20
                            for j in range(20):
                                if word == 12 and j >= 16:
                                    continue
                                code = stream[4 * i + j // 5]
                                trit = code // (3 ** (j % 5)) % 3 - 1
                                half = int(word > (6 if j < 8 else 5))
                                actual += trit * x[offset + j] * scales[2 * plane + half]
                    assert actual == expected
                    checked += 1
    print(f"{checked} staged rows matched at 2, 4, 8 and 16 warps")


if __name__ == "__main__":
    check()

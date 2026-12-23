"""Check the split MMA lane mapping independently of CUDA compilation."""

import unittest


def operand(rows, cols, offset):
    return [[((r*31 + c*17 + offset) % 251) - 125 for c in range(cols)] for r in range(rows)]


def reference(a, b, c):
    return [[c[r][j] + sum(x*y for x,y in zip(a[r], b[j])) for j in range(8)]
            for r in range(16)]


def pack_fragment(a, b, c, width):
    # Per lane, one group of four signed bytes or two halves for each K slice.
    lhs, rhs, accumulators = [], [], []
    for lane in range(32):
        g, p = divmod(lane, 4)
        def group(row, k):
            start = (k * 4 + p) * width
            return row[start:start+width]

        lhs.append([group(a[g + (i % 2)*8], i // 2) for i in range(4)])
        rhs.append([group(b[g], k) for k in range(2)])
        accumulators.append([c[g + (i//2)*8][p*2 + i%2] for i in range(4)])
    return lhs, rhs, accumulators


def accumulate(lhs, rhs, accumulators, order):
    # Reconstruct each output using the contributing lanes of each small tile.
    out = [[None]*8 for _ in range(16)]
    for lane in range(32):
        g, p = divmod(lane, 4)
        for j in range(4):
            col = p*2 + j%2
            row = g + 8*(j//2)
            value = accumulators[lane][j]
            for k in range(2):
                for part in range(4):
                    a = lhs[4*g+part][order[k*2+j//2]]
                    b = rhs[4*col+part][k]
                    value += sum(x*y for x,y in zip(a,b))
            assert out[row][col] is None
            out[row][col] = value
    return out


class TuringFragments(unittest.TestCase):
    def test_split_k_and_row_groups_match_dense(self):
        for width in (2,4):
            a = operand(16,8*width,11)
            b = operand(8,8*width,47)
            c = operand(16,8,73)
            fragments = pack_fragment(a,b,c,width)
            self.assertEqual(accumulate(*fragments,[0,1,2,3]),reference(a,b,c))
            self.assertNotEqual(accumulate(*fragments,[0,2,1,3]),reference(a,b,c))

    def test_butterfly_reduction_all_lanes(self):
        values = [(i * 7919) ^ (0xffffffff if i%3 else 0) for i in range(32)]
        for operation, expected in [(max,max(values)), (lambda a,b:(a+b)&0xffffffff, sum(values)&0xffffffff)]:
            lanes = values[:]
            for distance in (16,8,4,2,1):
                lanes = [operation(v,lanes[i^distance]) for i,v in enumerate(lanes)]
            self.assertEqual(lanes,[expected]*32)


if __name__ == "__main__":
    unittest.main()

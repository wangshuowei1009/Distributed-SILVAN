"""Shared 128-bit Message model; not physical network traffic."""
MESSAGE_BITS = 128

def pack(bits):
    """One directed-link record bundle, split into B-bit blocks."""
    if bits < 0:
        raise ValueError("negative record length")
    return (bits + MESSAGE_BITS - 1) // MESSAGE_BITS

def record_bits(n):
    # The original DV record: 8-bit type tag, node ID, distance, two 64-bit fields.
    return 136 + (n - 1).bit_length() + n.bit_length()

def distance_vector_messages(n, m, diameter):
    """Full-vector synchronous exact BC CORE, no initialization/final gather."""
    return 2 * m * (2 * diameter + 1) * pack(n * record_bits(n))

def brandes_messages(n, m):
    """Communication-optimized exact Brandes CORE, one 128-bit record/link."""
    return 2 * m * (n - 1)

def tree_setup(g):
    return 2*g.m + 5*(g.n-1)

def group_aggregation(bins):
    return (
        sum(pack(72+192*x) for x in bins)+2*(len(bins)),
        sum(pack(72+1792*x) for x in bins)+2*(len(bins)),
    )

def topk_check(g):
    return sum(pack(72+(g.I+128)*s) for s in g.sub[1:])+2*(g.n-1)

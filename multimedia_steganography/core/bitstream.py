import random

MAGIC = b"STEG"
HEADER_SIZE = len(MAGIC) + 4  # 4-byte payload length


def bytes_to_bits(data: bytes):
    for byte in data:
        for shift in range(7, -1, -1):
            yield (byte >> shift) & 1


def bits_to_bytes(bits):
    result = bytearray()
    for i in range(0, len(bits) - 7, 8):
        value = 0
        for bit in bits[i:i + 8]:
            value = (value << 1) | bit
        result.append(value)
    return bytes(result)


def build_header(payload: bytes) -> bytes:
    return MAGIC + len(payload).to_bytes(4, "big")


def parse_header(header: bytes) -> int:
    if len(header) < HEADER_SIZE or header[:4] != MAGIC:
        raise ValueError("No valid STEG payload found.")
    return int.from_bytes(header[4:8], "big")


def shuffled_indices(total: int, password: str):
    """Deterministic permutation of [0, total) seeded by password."""
    idx = list(range(total))
    random.Random(password).shuffle(idx)
    return idx
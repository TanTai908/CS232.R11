"""
Security and correctness test suite.

Run:
    pytest experiments/security_tests.py -v
"""
import io, os, zlib
import pytest
from PIL import Image

from core.crypto import encrypt_payload, decrypt_payload
from adapters.image_adapter import ImageAdapter


@pytest.fixture
def cover(tmp_path):
    img = Image.effect_noise((512, 512), 40).convert("RGB")
    p = tmp_path / "cover.png"
    img.save(p)
    return p


@pytest.fixture
def adapter():
    return ImageAdapter()


def test_roundtrip(adapter, cover, tmp_path):
    secret = b"hello multimedia"
    enc = encrypt_payload(zlib.compress(secret), "pw")
    out = tmp_path / "stego.png"
    adapter.encode(str(cover), str(out), enc, "pw")
    assert zlib.decompress(decrypt_payload(adapter.decode(str(out), "pw"), "pw")) == secret


def test_wrong_password_fails(adapter, cover, tmp_path):
    enc = encrypt_payload(b"data", "correct")
    out = tmp_path / "stego.png"
    adapter.encode(str(cover), str(out), enc, "correct")
    with pytest.raises(ValueError, match="Decryption failed"):
        decrypt_payload(adapter.decode(str(out), "correct"), "wrong")


def test_wrong_stego_password_fails_to_decode(adapter, cover, tmp_path):
    enc = encrypt_payload(b"data", "pw")
    out = tmp_path / "stego.png"
    adapter.encode(str(cover), str(out), enc, "pw")
    # decoding with wrong stego password should fail header parse or garbage-payload
    with pytest.raises(Exception):
        adapter.decode(str(out), "different-password")


def test_capacity_enforced(adapter, cover):
    cap = adapter.capacity_bytes(str(cover))
    with pytest.raises(ValueError):
        adapter.encode(str(cover), "x.png", b"\x00" * (cap + 1), "pw")


def test_plain_image_has_no_payload(adapter, cover):
    with pytest.raises(ValueError, match="No valid STEG"):
        adapter.decode(str(cover), "any-password")


def test_ciphertext_is_indistinguishable():
    """Same plaintext, different salt/nonce → different ciphertext every time."""
    a = encrypt_payload(b"same", "pw")
    b = encrypt_payload(b"same", "pw")
    assert a != b


def test_corruption_detected(adapter, cover, tmp_path):
    enc = encrypt_payload(b"important data", "pw")
    out = tmp_path / "stego.png"
    adapter.encode(str(cover), str(out), enc, "pw")

    # Flip a bit at a channel the decoder actually reads from.
    # The adapter reads channels in shuffled_indices(total_channels, password) order.
    from core.bitstream import shuffled_indices

    img = Image.open(out).convert("RGB")
    flat = [c for px in img.getdata() for c in px]
    order = shuffled_indices(len(flat), "pw")

    # corrupt ~32 embedded bits to be unambiguously wrong
    for k in order[:32]:
        flat[k] ^= 0x01

    # reassemble and save
    new_px = [tuple(flat[i:i + 3]) for i in range(0, len(flat), 3)]
    img.putdata(new_px)
    img.save(out)

    with pytest.raises(ValueError):
        decrypt_payload(adapter.decode(str(out), "pw"), "pw")
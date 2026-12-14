
import numpy as np
from PIL import Image

from core.bitstream import (
    bytes_to_bits, bits_to_bytes, build_header, parse_header,
    HEADER_SIZE, shuffled_indices,
)
from core.media import MediaAdapter
from metrics import psnr, ssim_score


def _block_variances(gray: np.ndarray, B: int) -> np.ndarray:
    """Per-block variance for an HxW grayscale array, using BxB blocks."""
    h_blocks = gray.shape[0] // B
    w_blocks = gray.shape[1] // B
    trimmed = gray[: h_blocks * B, : w_blocks * B]
    blocks = trimmed.reshape(h_blocks, B, w_blocks, B)
    return blocks.var(axis=(1, 3))


class AdaptiveImageAdapter(MediaAdapter):
    """Same interface as ImageAdapter; higher PSNR/SSIM at low payloads."""

    name = "image_adaptive"
    BLOCK = 4
    PERCENTILE = 60  # embed in top 40% variance blocks

    # ------------------------------------------------------------------ #
    #  mask + eligible-channel helpers
    # ------------------------------------------------------------------ #
    def _mask(self, arr: np.ndarray) -> np.ndarray:
        """Return an HxW boolean mask of eligible pixels.

        Computed on *quantized* channels (LSB stripped) so that the mask
        is invariant to the LSB flips performed during embedding.
        """
        quantized = (arr & 0xFE).astype(np.float64)
        gray = quantized.mean(axis=2)
        var = _block_variances(gray, self.BLOCK)

        if var.size == 0:
            return np.zeros(gray.shape, dtype=bool)

        thresh = np.percentile(var, self.PERCENTILE)
        h, w = gray.shape
        mask = np.zeros((h, w), dtype=bool)
        for by in range(var.shape[0]):
            for bx in range(var.shape[1]):
                if var[by, bx] >= thresh:
                    y0, x0 = by * self.BLOCK, bx * self.BLOCK
                    mask[y0:y0 + self.BLOCK, x0:x0 + self.BLOCK] = True
        return mask

    @staticmethod
    def _eligible_channels(mask: np.ndarray) -> list[int]:
        """Flat channel indices (R,G,B per pixel) inside the mask."""
        pixel_indices = np.argwhere(mask.reshape(-1)).ravel()
        channels: list[int] = []
        for pidx in pixel_indices:
            base = int(pidx) * 3
            channels.extend([base, base + 1, base + 2])
        return channels

    # ------------------------------------------------------------------ #
    #  MediaAdapter interface
    # ------------------------------------------------------------------ #
    def capacity_bytes(self, path: str) -> int:
        img = Image.open(path).convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)
        mask = self._mask(arr)
        return int(mask.sum()) * 3 // 8 - HEADER_SIZE

    def encode(self, cover_path, out_path, payload, password):
        img = Image.open(cover_path).convert("RGB")
        h, w = img.height, img.width
        arr = np.asarray(img, dtype=np.uint8).copy()

        mask = self._mask(arr)
        eligible_channels = self._eligible_channels(mask)
        if not eligible_channels:
            raise ValueError(
                "No eligible blocks for adaptive embedding "
                "(image may be too uniform)."
            )

        data = build_header(payload) + payload
        bits = list(bytes_to_bits(data))
        if len(bits) > len(eligible_channels):
            raise ValueError(
                f"Payload too large for adaptive embedding: "
                f"{len(bits)} bits > {len(eligible_channels)} eligible channels."
            )

        order = shuffled_indices(len(eligible_channels), password)
        flat = arr.reshape(-1)
        for bit_idx, k in enumerate(order):
            if bit_idx >= len(bits):
                break
            ch = eligible_channels[k]
            flat[ch] = (flat[ch] & 0xFE) | bits[bit_idx]

        Image.fromarray(flat.reshape(h, w, 3)).save(out_path, format="PNG")

    def decode(self, stego_path, password):
        img = Image.open(stego_path).convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)
        mask = self._mask(arr)
        eligible_channels = self._eligible_channels(mask)

        if not eligible_channels:
            raise ValueError("No eligible blocks for adaptive extraction.")

        flat = arr.reshape(-1)
        order = shuffled_indices(len(eligible_channels), password)

        def read_bits(n: int) -> list[int]:
            out: list[int] = []
            for i in range(n):
                ch = eligible_channels[order[i]]
                out.append(int(flat[ch] & 1))
            return out

        header = bits_to_bytes(read_bits(HEADER_SIZE * 8))
        payload_size = parse_header(header)
        total_bits = (HEADER_SIZE + payload_size) * 8
        raw = bits_to_bytes(read_bits(total_bits))
        return raw[HEADER_SIZE:]

    def quality(self, cover_path, stego_path):
        return {
            "psnr": psnr(cover_path, stego_path),
            "ssim": ssim_score(cover_path, stego_path),
        }
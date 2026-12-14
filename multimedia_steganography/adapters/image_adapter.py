from PIL import Image
from pathlib import Path

from core.bitstream import (
    bytes_to_bits, bits_to_bytes, build_header, parse_header,
    HEADER_SIZE, shuffled_indices,
)
from core.media import MediaAdapter
from metrics import psnr, ssim_score


class ImageAdapter(MediaAdapter):
    name = "image"

    def capacity_bytes(self, path: str) -> int:
        img = Image.open(path).convert("RGB")
        return (img.width * img.height * 3) // 8 - HEADER_SIZE

    # ---------- internal: bit <-> channel helpers ----------
    @staticmethod
    def _flatten(img: Image.Image):
        return list(img.get_flattened_data())  # tuples of (r,g,b)

    @staticmethod
    def _unflatten(pixels, size):
        out = Image.new("RGB", size)
        out.putdata(pixels)
        return out

    # ---------- encode ----------
    def encode(self, cover_path, out_path, payload, password):
        cover = Image.open(cover_path).convert("RGB")
        data = build_header(payload) + payload
        bits = list(bytes_to_bits(data))

        total_channels = cover.width * cover.height * 3
        if len(bits) > total_channels:
            raise ValueError(f"Payload too big ({len(bits)} bits > {total_channels}).")

        pixels = self._flatten(cover)
        order = shuffled_indices(total_channels, password)  # key-based embedding

        # rebuild pixel tuples with LSBs set in shuffled order
        flat = [c for px in pixels for c in px]  # flat channel list
        for bit_idx, ch_idx in enumerate(order):
            if bit_idx >= len(bits):
                break
            flat[ch_idx] = (flat[ch_idx] & 0xFE) | bits[bit_idx]

        new_pixels = [tuple(flat[i:i + 3]) for i in range(0, len(flat), 3)]
        self._unflatten(new_pixels, cover.size).save(out_path, format="PNG")

    # ---------- decode ----------
    def decode(self, stego_path, password):
        img = Image.open(stego_path).convert("RGB")
        flat = [c for px in img.get_flattened_data() for c in px]
        order = shuffled_indices(len(flat), password)

        # read header bits first
        header_bits = [flat[order[i]] & 1 for i in range(HEADER_SIZE * 8)]
        header = bits_to_bytes(header_bits)
        payload_size = parse_header(header)

        total_bits = (HEADER_SIZE + payload_size) * 8
        if total_bits > len(order):
            raise ValueError("Corrupted header or wrong password.")

        bits = [flat[order[i]] & 1 for i in range(total_bits)]
        raw = bits_to_bytes(bits)
        return raw[HEADER_SIZE:]

    def quality(self, cover_path, stego_path):
        return {"psnr": psnr(cover_path, stego_path),
                "ssim": ssim_score(cover_path, stego_path)}
from abc import ABC, abstractmethod


class MediaAdapter(ABC):
    """Every media type (image/audio/video) implements these four methods."""

    name: str = "base"

    @abstractmethod
    def capacity_bytes(self, path: str) -> int:
        """Maximum payload bytes that can be embedded."""

    @abstractmethod
    def encode(self, cover_path: str, out_path: str, payload: bytes, password: str) -> None:
        """Embed encrypted payload into cover, write stego file."""

    @abstractmethod
    def decode(self, stego_path: str, password: str) -> bytes:
        """Extract & return raw encrypted payload bytes."""

    @abstractmethod
    def quality(self, cover_path: str, stego_path: str) -> dict:
        """Return imperceptibility metrics (PSNR/SSIM etc.)."""
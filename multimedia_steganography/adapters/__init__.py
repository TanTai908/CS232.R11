from .image_adapter import ImageAdapter
from .audio_adapter import AudioAdapter
from .video_adapter import VideoAdapter

ADAPTERS = {
    "image": ImageAdapter(),
    "audio": AudioAdapter(),
    "video": VideoAdapter(),
}


def get_adapter(media_type: str):
    if media_type not in ADAPTERS:
        raise ValueError(f"Unknown media type: {media_type}")
    return ADAPTERS[media_type]


def adapter_for_extension(filename: str):
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext in {"png", "bmp", "tiff", "tif", "jpg", "jpeg", "webp"}:
        return ADAPTERS["image"], "image"
    if ext in {"wav"}:
        return ADAPTERS["audio"], "audio"
    if ext in {"mp4", "avi", "mov", "mkv"}:
        return ADAPTERS["video"], "video"
    raise ValueError(f"Unsupported extension: {ext}")
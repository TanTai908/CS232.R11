import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim


def psnr(original_path, stego_path):
    a = np.asarray(Image.open(original_path).convert("RGB"), float)
    b = np.asarray(Image.open(stego_path).convert("RGB"), float)
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255 ** 2 / mse))


def ssim_score(original_path, stego_path):
    a = np.asarray(Image.open(original_path).convert("RGB"))
    b = np.asarray(Image.open(stego_path).convert("RGB"))
    return float(ssim(a, b, channel_axis=2))


def chi_square_lsb_score(image_path, block_size=256):
    img = np.asarray(Image.open(image_path).convert("RGB")).flatten()
    scores = []
    for i in range(0, len(img) - block_size, block_size):
        block = img[i:i + block_size]
        pairs = [(block[block == v].size, block[block == v + 1].size)
                 for v in range(0, 256, 2)]
        obs = np.array([p[0] for p in pairs], float)
        exp = np.array([(p[0] + p[1]) / 2 for p in pairs], float)
        exp = np.where(exp == 0, 1e-9, exp)
        scores.append(np.sum((obs - exp) ** 2 / exp))
    return float(np.mean(scores))
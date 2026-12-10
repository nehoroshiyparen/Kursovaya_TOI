"""Эксперимент с рангом разложения двух JPG. Запуск: python images.py."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "results"
OUT.mkdir(exist_ok=True)
PSNR_TARGET = 30

def prepare_images():
    # Исходники входят в архив. Этот блок позволяет создать их заново.
    from skimage import data
    photo = Image.fromarray(data.camera())
    photo.save(DATA / "camera.jpg", quality=94)
    photo.filter(ImageFilter.GaussianBlur(radius=3)).save(DATA / "soft.jpg", quality=94)

def main():
    if not all((DATA / name).exists() for name in ("camera.jpg", "soft.jpg")):
        prepare_images()
    rows = []
    fig, grid = plt.subplots(2, 4, figsize=(10, 5.5), layout="constrained")
    curve, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for i, (name, title) in enumerate([("camera", "Фотография"), ("soft", "После сглаживания")]):
        path = DATA / f"{name}.jpg"
        x = np.asarray(Image.open(path).convert("L"), dtype=float) / 255
        m, n = x.shape
        grid[i, 0].imshow(x, cmap="gray", vmin=0, vmax=1)
        grid[i, 0].set_title(title)
        for j, method in enumerate(["PCA", "SVD"]):
            mu = x.mean(axis=0) if method == "PCA" else np.zeros(n)
            u, s, vt = np.linalg.svd(x - mu, full_matrices=False)
            # tail[k] равен квадрату ошибки Фробениуса при сохранении k компонент.
            tail = np.r_[np.cumsum((s[::-1] ** 2))[::-1], 0.]
            psnr = -10 * np.log10(np.maximum(tail / (m * n), 1e-30))
            k = int(np.flatnonzero(psnr >= PSNR_TARGET)[0])
            rec = (u[:, :k] * s[:k]) @ vt[:k] + mu
            assert np.isclose(np.sum((x-rec)**2), tail[k])
            # Храним произведение U_k и S_k, поэтому диагональ отдельно не нужна.
            payload = dict(left=(u[:, :k] * s[:k]).astype("float32"),
                           right=vt[:k].astype("float32"))
            if method == "PCA":
                payload["mean"] = mu.astype("float32")
            npz = OUT / f"{name}_{method}.npz"
            np.savez_compressed(npz, **payload)
            count = sum(a.size for a in payload.values())
            rows.append(dict(image=name, method=method, k=k, psnr=psnr[k],
                             previous_psnr=psnr[k-1], loss_pct=100*tail[k]/tail[0],
                             values=count, gain=m*n/count, jpg_bytes=path.stat().st_size,
                             npz_bytes=npz.stat().st_size))
            grid[i, j+1].imshow(rec, cmap="gray", vmin=0, vmax=1)
            grid[i, j+1].set_title(f"{method}, k = {k}")
            ax.plot(range(1, 101), psnr[1:101], ls=["-", "--"][j], color=["#185c73","#b05e25"][i],
                    label=f"{title}, {method}")
            if method == "SVD":
                grid[i, 3].imshow((u[:, :10]*s[:10])@vt[:10], cmap="gray", vmin=0, vmax=1)
                grid[i, 3].set_title("SVD, k = 10")
    for a in grid.flat:
        a.axis("off")
    ax.axhline(PSNR_TARGET, color="gray", lw=1, ls=":")
    ax.set(xlabel="Число компонент k", ylabel="PSNR, дБ")
    ax.legend(fontsize=9)
    fig.savefig(OUT/"reconstruction.png", dpi=180)
    curve.savefig(OUT/"rank.png", dpi=180)
    pd.DataFrame(rows).to_csv(OUT/"images.csv", index=False)

if __name__ == "__main__":
    main()

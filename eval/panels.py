"""Generate the replay films and print-size figures from the same frame traces."""

import colorsys
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from hands import METHODS
from names import species_name
from tcm.person import center_box

INK = "#142c28"
PAPER = "#f7f4e9"
MINT = "#b9edbe"
ORANGE = "#ff774d"
FIG = Path("figures/replay")


@lru_cache(None)
def font(size):
    return ImageFont.truetype(matplotlib.font_manager.findfont("DejaVu Sans"), size)


def tile(image, width, height, label="", dark=False):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    base = Image.new("RGB", (width, height), INK if dark else PAPER)
    cap = 32 if label else 0
    img = ImageOps.contain(image, (width, height - cap), Image.Resampling.LANCZOS)
    base.paste(img, ((width - img.width) // 2, (height - cap - img.height) // 2))
    if label:
        draw = ImageDraw.Draw(base)
        size = 18
        while draw.textlength(label, font=font(size)) > width - 10 and size > 11:
            size -= 1
        draw.text((width / 2, height - 17), label, font=font(size), fill=PAPER if dark else INK, anchor="mm")
    return base


def grid(images, cols, gap=5):
    w, h = images[0].size
    rows = (len(images) + cols - 1) // cols
    panel = Image.new("RGB", (cols * (w + gap) - gap, rows * (h + gap) - gap), PAPER)
    for i, img in enumerate(images):
        panel.paste(img, ((i % cols) * (w + gap), (i // cols) * (h + gap)))
    return panel


def silhouette(mask):
    return ImageOps.colorize(Image.fromarray(mask.astype(np.uint8) * 255), PAPER, INK)


def overlay(rgb, mask, box=None):
    tinted = np.where(mask[..., None] > 0, 0.42 * rgb + 0.58 * np.array([253, 102, 45]), rgb).astype(np.uint8)
    if box:
        x, y, r, b = map(round, box)
        cv2.rectangle(tinted, (x, y), (r, b), (174, 255, 179), 3)
    return Image.fromarray(tinted)


@lru_cache(256)
def crop(path, box):
    with Image.open(path) as img:
        photo = img.crop(box).convert("RGB")
    photo.thumbnail((640, 480))
    return photo


def photo(row):
    return crop(row.image_path, tuple(map(int, row.mask_crop_xyxy)))


def video(path, frames, fps):
    first = next(frames)
    w, h = first.size
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{w}x{h}",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "21",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        proc.stdin.write(first.tobytes())
        for image in frames:
            proc.stdin.write(image.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(path)


def charts(table, series, fps, windows):
    plt.rcParams.update(
        {
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 12,
        }
    )
    n = len(series[0])
    names = [
        "Selfie / raw",
        "Selfie / filtered",
        "Hand / filtered",
        "Four puppets",
        "Distinct",
        table.library[5],
        table.library[5] + " + damper",
    ]
    fig, (ax, gap) = plt.subplots(
        2, 1, figsize=(12, 6.3), height_ratios=[2.8, 1], sharex=True, layout="constrained"
    )
    for a, b in windows:
        for plot in (ax, gap):
            plot.axvspan(a / fps, (b + 1) / fps, color="#d5e7cb", zorder=0)
        ax.text((a + b + 1) / 2 / fps, -0.86, f"{a}–{b}", ha="center", size=10)
    ids = {}
    for i, trace in enumerate(series[:7]):
        colors = []
        for item in trace.id:
            if item == "":
                colors.append((0.88, 0.88, 0.86))
                continue
            j = ids.setdefault(item, len(ids))
            colors.append(colorsys.hls_to_rgb((j * 0.61803) % 1, 0.38 + 0.2 * (j % 2), 0.63))
        ax.imshow([colors], extent=(0, n / fps, i - 0.32, i + 0.32), aspect="auto", interpolation="nearest")
        cuts = np.where(trace.id.values[1:] != trace.id.values[:-1])[0] + 1
        ax.vlines(cuts / fps, i - 0.32, i + 0.32, color=PAPER, lw=0.75)
    ax.set(yticks=range(7), yticklabels=names, ylim=(6.6, -1.5), xlim=(0, n / fps))
    ax.set_title("One colour per photo    /    Green bands mark holds by frame number", loc="left", pad=10)
    for i, color in [(5, "#ce542a"), (2, INK)]:
        gap.plot(np.arange(n) / fps, series[i].gap, color=color, lw=1.45, label=names[i])
    gap.legend(frameon=False, ncol=2, loc="upper right")
    gap.set(xlabel="Seconds", ylabel="IoU lead")
    fig.savefig(FIG / "timeline.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    points = {}
    for row in table.iloc[2:].itertuples():
        ax.scatter(row.switches, row.shown_iou, color="#cd4820" if row.row == 6 else INK, s=70)
        label = row.library + (" + damper" if row.row == 6 else "")
        points.setdefault((row.switches, row.shown_iou), []).append(label)
    for (x, y), labels in points.items():
        left = x > table.switches.max() * 0.7 or "damper" in labels[0]
        offset = (-7 if left else 7, -14 if "damper" in labels[0] else 7)
        ax.annotate(
            " / ".join(labels),
            (x, y),
            xytext=offset,
            ha="right" if left else "left",
            textcoords="offset points",
        )
    ax.margins(x=0.18, y=0.18)
    ax.set(xlabel="Photo changes within holds   /   fewer is steadier", ylabel="Mean displayed IoU")
    ax.grid(alpha=0.15)
    fig.savefig(FIG / "tradeoff.png", dpi=160)
    plt.close(fig)


def render(out, frames, fps, masks, queries, windows, rows, libraries, series, table, clusters, cfg):
    FIG.mkdir(exist_ok=True, parents=True)
    box = center_box(frames[0].shape, cfg)
    charts(table, series, fps, windows)
    samples = [min(len(frames) - 1, round(t * fps)) for t in (0.4, 1.6, 2.5, 4.8, 6.5, 7.7, 9.6, 13.4)]

    def comparison(f):
        return [
            tile(
                overlay(frames[f], m, box if j in (2, 3, 5) else None),
                352,
                230,
                f"{label}   /   {f / fps:.1f}s",
                True,
            )
            for j, (m, label) in enumerate(zip(masks[f], METHODS))
        ]

    video(out / "hands.mp4", (grid(comparison(f), 3, 4) for f in range(len(frames))), fps)
    grid([item for f in samples for item in comparison(f)], 6).save(FIG / "hands.jpg", quality=90)

    def demo(i, f):
        name, method = rows[i]
        meta, animals = libraries[name]
        row = series[i].iloc[f]
        j = int(row["index"])
        blank = Image.new("RGB", (128, 128), INK)
        animal = silhouette(animals[j]) if j >= 0 else blank
        result = photo(meta.iloc[j]) if j >= 0 and name != "Four" else animal
        if row.mirrored:
            animal, result = ImageOps.mirror(animal), ImageOps.mirror(result)
        caption = species_name(row.species) if j >= 0 else "No match"
        camera = overlay(frames[f], masks[f, method], box if method else None)
        hold = "hold" if row.hold else "moving"
        parts = [
            tile(camera, 448, 284, f"{f / fps:.1f}s   /   {hold}   /   {METHODS[method]}", True),
            tile(silhouette(queries[method, f]), 218, 284, "Query", True),
            tile(animal, 218, 284, f"IoU  {row.shown:.3f}", True),
        ]
        if name == "Four":
            parts[-1] = tile(animal, 320, 284, f"{caption}   /   {row.shown:.3f}", True)
        else:
            parts.append(tile(result, 340, 284, caption, True))
        return Image.fromarray(np.hstack([np.asarray(p) for p in parts]))

    for i in range(7):
        video(out / f"row{i}.mp4", (demo(i, f) for f in range(len(frames))), fps)
        grid([demo(i, f) for f in samples], 1).save(FIG / f"strip{i}.jpg", quality=87)
    meta, animals = libraries["Filtered"]
    examples = sorted(clusters.items(), key=lambda x: -len(x[1]))[:4]
    tiles = []
    cols = min(5, max(len(members) for _, members in examples))
    for leader, members in examples:
        for j in [leader] + [j for j in members if j != leader][:4]:
            label = ("Keep" if j == leader else "Drop") + f"   {meta.p_clean[j]:.3f}"
            tiles.append(tile(silhouette(animals[j]), 200, 200, label, j == leader))
        while len(tiles) % cols:
            tiles.append(Image.new("RGB", (200, 200), PAPER))
    # Arrange pairs two across on narrow clusters.
    if cols == 2 and len(tiles) == 8:
        tiles = [grid(tiles[i : i + 2], 2, gap=2) for i in range(0, 8, 2)]
    grid(tiles, cols, gap=15).save(FIG / "groups.png")
    tiles = []
    for a, b in windows[:3] + windows[-1:]:
        f = (a + b) // 2
        tiles.append(tile(silhouette(queries[-1, f]), 176, 182, f"{f / fps:.1f}s", True))
        for i in (2, 5):
            trace = series[i].iloc[f]
            for j in [trace["index"], trace.second, trace.third]:
                if j < 0:
                    tiles.append(tile(silhouette(np.zeros((128, 128))), 176, 182, "No match"))
                    continue
                candidate = libraries[rows[i][0]][1][j]
                query = queries[-1, f]
                if (query & candidate[:, ::-1]).sum() > (query & candidate).sum():
                    candidate = candidate[:, ::-1]
                tiles.append(tile(silhouette(candidate), 176, 182, rows[i][0]))
    grid(tiles, 7).save(FIG / "neighbours.png")
    for path in FIG.iterdir():
        shutil.copyfile(path, out / path.name)

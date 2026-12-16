"""Draw experiment figures and record independent manual check points.

Pillow handles image I/O and drawing. The interactive picker imports Tk only
when requested, so the experiments work without a graphical display.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import pipeline as p
from layout import FRAMES


INK = "#102b40"
MUTED = "#526779"
ACCENTS = ("#007b78", "#3765b0", "#c05526")


def font(size):
    return ImageFont.load_default(size=size)


def chart(path, title, rows, labels, metrics):
    """Aligned horizontal bars, each column with its own zero-based scale.

    Each metric is a (CSV field, title, format specifier) triple. Missing
    measurements have a dash rather than an invented zero.
    """
    label_font, value_font = font(18), font(17)
    label_width = max(180, int(max(label_font.getlength(s) for s in labels)) + 24)
    step, pad, col = 37, 28, 360
    width = 2 * pad + label_width + len(metrics) * col
    fig = Image.new("RGB", (width, 118 + step * len(rows)), "white")
    draw = ImageDraw.Draw(fig)
    draw.text((pad, 19), title, font=font(26), fill=INK)
    draw.line((pad, 63, width - pad, 63), fill="#b2c8cf", width=2)
    for i, name in enumerate(labels):
        y = 117 + step * i
        if i % 2 == 0:
            draw.rectangle((pad - 8, y - 17, width - pad + 8, y + 17), fill="#f3f7fa")
        draw.text((pad, y), name, anchor="lm", font=label_font, fill=INK)
    for j, (key, heading, spec) in enumerate(metrics):
        x = pad + label_width + j * col
        color = ACCENTS[j % len(ACCENTS)]
        draw.text((x, 76), heading, font=font(18), fill=color)
        values = [r.get(key) for r in rows]
        maximum = max((v for v in values if v is not None), default=0)
        for i, value in enumerate(values):
            y = 117 + step * i
            if value is not None and maximum > 0 and value > 0:
                size = round((col - 130) * value / maximum)
                draw.rectangle((x, y - 6, x + size, y + 6), fill=color)
            label = format(value, spec) if value is not None else "-"
            draw.text((x + col - 16, y), label, anchor="rm", font=value_font, fill=INK)
    fig.save(path)


def fitted_view(image, max_w, max_h):
    """Nearest-neighbour preview and the exact source coordinates of its pixels."""
    h, w = image.shape[:2]
    scale = min(max_w / w, max_h / h)
    xs = np.rint(np.linspace(0, w - 1, max(1, round(w * scale)))).astype(int)
    ys = np.rint(np.linspace(0, h - 1, max(1, round(h * scale)))).astype(int)
    return image[ys[:, None], xs], xs, ys


def comparison(path, title, panels, columns=2, box=(520, 275)):
    """Draw copies of the same crop or different stages side by side."""
    w, h = box
    count = (len(panels) + columns - 1) // columns
    fig = Image.new("RGB", (columns * (w + 20) + 20, count * (h + 56) + 70), "white")
    draw = ImageDraw.Draw(fig)
    draw.text((20, 18), title, font=font(25), fill=INK)
    for i, (label, rgb) in enumerate(panels):
        x, y = 20 + (i % columns) * (w + 20), 64 + (i // columns) * (h + 56)
        preview, _, _ = fitted_view(rgb, w, h)
        ph, pw = preview.shape[:2]
        draw.text((x, y), label, font=font(18), fill=MUTED)
        draw.rectangle((x, y + 29, x + w - 1, y + h + 28), fill="#edf1f3")
        fig.paste(Image.fromarray(preview), (x + (w - pw) // 2, y + 29 + (h - ph) // 2))
    fig.save(path)


def residual_map(image, xy, errors):
    """Draw reprojection errors at the matched source keypoints."""
    panel = Image.fromarray(image)
    draw = ImageDraw.Draw(panel)
    for (x, y), error in zip(xy, errors):
        color = "#21e4d3" if error <= 3 else ("#ffb83d" if error <= 10 else "#ff435c")
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color, outline=INK)
    return np.asarray(panel)


def load_points(path, images, *, complete=False):
    """Validate frame-index keys, numeric coordinates, uniqueness and image bounds."""
    keys = [f"{i}-{i + 1}" for i in range(len(images) - 1)]
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(data, dict) or set(data) - set(keys):
        raise ValueError(f"{path}: expected a JSON object with keys {keys}")
    result = {}
    for i, key in enumerate(keys):
        rows = data.get(key, [])
        if not isinstance(rows, list) or len(rows) > 5:
            raise ValueError(f"{path}: {key} must be a list of at most 5 points")
        if complete and len(rows) != 5:
            raise ValueError(f"{path}: {key} needs 5 manual points ({len(rows)} saved). "
                             "Run ./run.sh --checkpoints first.")
        for row in rows:
            if (not isinstance(row, list) or len(row) != 4 or
                    any(type(v) not in (int, float) or not np.isfinite(v) for v in row)):
                raise ValueError(f"{path}: {key} needs numeric [x, y, x', y'] entries")
        for side in (0, 1):
            h, w = images[i + side].shape[:2]
            pts = [tuple(row[2 * side:2 * side + 2]) for row in rows]
            if any(not (0 <= x < w and 0 <= y < h) for x, y in pts):
                raise ValueError(f"{path}: {key} contains an out-of-bounds point")
            if len(set(pts)) != len(pts):
                raise ValueError(f"{path}: {key} contains a duplicate point")
        result[key] = rows
    return result


def save_points(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def pick_points(folder, output):
    """Click the same physical spot on the left and right, five times per pair."""
    import tkinter as tk
    from tkinter import ttk
    from PIL import ImageTk

    paths = p.frame_paths(folder)
    images = [p.read_rgb(path) for path in paths]
    data = load_points(output, images)
    keys = list(data)
    index = next((i for i, key in enumerate(keys) if len(data[key]) < 5), 0)
    pending = None
    cursor = None
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise ValueError("The point picker requires a graphical desktop with Tk.") from exc
    root.title("E3  |  수동 대응점")
    width = min(950, (root.winfo_screenwidth() - 70) // 2)
    height = max(1, min(720, root.winfo_screenheight() - 310))
    views = [fitted_view(img, width, height) for img in images]
    previews = [ImageTk.PhotoImage(Image.fromarray(view[0])) for view in views]
    status = tk.StringVar()
    ttk.Label(root, textvariable=status, padding=10).grid(row=0, column=0, columnspan=2)
    canvases = [tk.Canvas(root, highlightthickness=0, cursor="crosshair") for _ in (0, 1)]
    zoom = ttk.Label(root)
    zoom.grid(row=2, column=0, columnspan=2, pady=4)
    coords = tk.StringVar(value="클릭으로 선택하거나 방향키로 1픽셀씩 조정한 뒤 Enter를 누르세요.")
    ttk.Label(root, textvariable=coords).grid(row=3, column=0, columnspan=2)

    def redraw():
        key = keys[index]
        n = len(data[key])
        prompt = "왼쪽에서 점 선택" if pending is None else "오른쪽에서 같은 점 선택"
        if n == 5:
            prompt = "이 쌍 입력 완료"
        status.set(f"{paths[index].name}   →   {paths[index + 1].name}     {n}/5     {prompt}")
        for side, canvas in enumerate(canvases):
            i = index + side
            photo = previews[i]
            canvas.configure(width=photo.width(), height=photo.height())
            canvas.delete("all")
            canvas.create_image(0, 0, image=photo, anchor="nw")
            pts = [r[2 * side:2 * side + 2] for r in data[key]]
            if side == 0 and pending is not None:
                pts.append(pending)
            h, w = images[i].shape[:2]
            for j, (x, y) in enumerate(pts):
                u, v = x * (photo.width() - 1) / (w - 1), y * (photo.height() - 1) / (h - 1)
                canvas.create_oval(u - 6, v - 6, u + 6, v + 6, outline="cyan", width=2)
                canvas.create_text(u + 11, v - 11, text=str(j + 1), fill="yellow")

    def position(event, side):
        _, xs, ys = views[index + side]
        return [int(xs[min(max(0, event.x), len(xs) - 1)]),
                int(ys[min(max(0, event.y), len(ys) - 1)])]

    def magnify(side, point):
        nonlocal cursor
        x, y = point
        cursor = side, point
        image = images[index + side]
        ys = np.clip(y + np.arange(-13, 14), 0, len(image) - 1)
        xs = np.clip(x + np.arange(-20, 21), 0, image.shape[1] - 1)
        patch = image[ys[:, None], xs].repeat(5, axis=0).repeat(5, axis=1)
        patch[67, 82:99] = patch[67, 106:123] = (0, 255, 255)
        patch[47:64, 102] = patch[71:88, 102] = (0, 255, 255)
        zoom.photo = ImageTk.PhotoImage(Image.fromarray(patch))
        zoom.configure(image=zoom.photo)
        coords.set(f"{paths[index + side].name}    x = {x}, y = {y}    ·    원본 픽셀 좌표")

    def select(side, pt):
        nonlocal pending
        rows = data[keys[index]]
        if len(rows) == 5 or side != int(pending is not None):
            return
        if any(row[2 * side:2 * side + 2] == pt for row in rows):
            status.set("이미 고른 점입니다. 다른 위치를 선택하세요.")
            return
        if side == 0:
            pending = pt
        else:
            rows.append(pending + pt)
            pending = None
            save_points(output, data)
        redraw()

    def keypress(event):
        if cursor is None:
            return
        side, point = cursor
        if event.keysym == "Return":
            select(side, point)
            return
        step = {"Left": (-1, 0), "Right": (1, 0), "Up": (0, -1), "Down": (0, 1)}
        if event.keysym in step:
            dx, dy = step[event.keysym]
            h, w = images[index + side].shape[:2]
            magnify(side, [min(w - 1, max(0, point[0] + dx)),
                           min(h - 1, max(0, point[1] + dy))])

    def undo():
        nonlocal pending
        if pending is not None:
            pending = None
        elif data[keys[index]]:
            data[keys[index]].pop()
            save_points(output, data)
        redraw()

    def move(step):
        nonlocal index, pending, cursor
        index = min(len(keys) - 1, max(0, index + step))
        pending = cursor = None
        zoom.configure(image="")
        coords.set("방향키로 한 픽셀씩 조정하고 Enter로 선택할 수 있습니다.")
        redraw()

    for side, canvas in enumerate(canvases):
        canvas.grid(row=1, column=side, padx=3)
        canvas.bind("<Button-1>", lambda e, s=side: select(s, position(e, s)))
        canvas.bind("<Motion>", lambda e, s=side: magnify(s, position(e, s)))
    root.bind("<KeyPress>", keypress)
    controls = ttk.Frame(root, padding=8)
    controls.grid(row=4, column=0, columnspan=2)
    for name, action in (("이전 쌍", lambda: move(-1)), ("마지막 점 취소", undo),
                         ("다음 쌍", lambda: move(1)), ("닫기 (쌍마다 자동 저장)", root.destroy)):
        ttk.Button(controls, text=name, command=action).pack(side="left", padx=4)
    redraw()
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Manually mark five independent E3 points per pair.")
    parser.add_argument("--checkpoints", action="store_true", required=True)
    parser.add_argument("--set1", type=Path, default=p.ROOT / FRAMES / "set1_frames")
    parser.add_argument("--points", type=Path, default=p.ROOT / "scratch/checkpoints.json")
    args = parser.parse_args()
    try:
        pick_points(args.set1, args.points)
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")

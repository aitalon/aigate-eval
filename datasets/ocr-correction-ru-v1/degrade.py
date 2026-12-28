"""Pixel degradations and forward mapping from clean coordinates to image pixels."""

import cv2
import numpy as np
import random

cv2.setNumThreads(1)
QUALITIES = ("clean", "scan", "phone", "low", "extreme")


def project(boxes, matrix):
    if not boxes:
        return []
    a = np.asarray(boxes, dtype=np.float32)
    corners = a[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
    return (
        cv2.perspectiveTransform(corners, np.array(matrix, dtype=np.float64))
        .astype(np.float64)
        .round(2)
        .tolist()
    )


def degrade(base, quality, seed):
    h, w = base.shape[:2]
    r = random.Random(seed)
    u = r.uniform
    mat = np.eye(3)
    params = dict(seed=seed, quality=quality, occlusions=[])
    out = base
    jpeg = None
    sigma = noise = 0
    if quality == "scan":
        angle = u(-1.45, 1.45)
        mat[:2] = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 0.965)
        out = cv2.warpAffine(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), mat[:2], (w, h), borderValue=240)
        strips = []
        for _ in range(r.randint(0, 4)):
            x = r.randrange(w)
            color = r.randint(205, 242)
            out[:, x] = np.minimum(out[:, x], color)
            strips.append([x, color])
        params.update(rotation=angle, streaks=strips, grayscale=True)
        noise = u(1, 4.1)
        sigma = u(0.35, 0.86)
        jpeg = r.randint(76, 90)
    if quality in ("phone", "extreme"):
        severe = quality == "extreme"
        margin = 0.11 if severe else 0.075
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        tilt = u(-0.065, 0.065)
        target = np.float32(
            [
                [w * (margin + u(-0.048, 0.05)), h * (margin + u(-0.04, 0.04) - tilt / 2)],
                [w * (1 - margin + u(-0.04, 0.04)), h * (margin + u(-0.04, 0.04) + tilt / 2)],
                [w * (1 - margin + u(-0.047, 0.05)), h * (1 - margin + u(-0.038, 0.038) + tilt / 2)],
                [w * (margin + u(-0.04, 0.04)), h * (1 - margin + u(-0.04, 0.04) - tilt / 2)],
            ]
        )
        mat = cv2.getPerspectiveTransform(corners, target)
        bg = r.choice([(62, 78, 102), (95, 98, 103), (37, 41, 46), (92, 142, 182), (122, 115, 107)])
        shadow = u(0.43, 0.78) if severe else u(0.62, 0.91)
        glare = u(0.07, 0.28) if severe else u(0.03, 0.16)
        cx, cy = u(0.1, 0.9), u(0.1, 0.9)
        y, x = np.mgrid[0:1:48j, 0:1:48j].astype("float32")
        axis = x if r.random() < 0.5 else y
        reverse = r.random() < 0.5
        light = shadow + (0.98 - shadow) * (1 - axis if reverse else axis)
        light += glare * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) * 26)
        out = cv2.warpPerspective(base, mat, (w, h), borderValue=bg)
        illumination = cv2.resize(light, (w, h))
        out = cv2.multiply(out, cv2.merge([illumination] * 3), dtype=cv2.CV_8U)
        params.update(
            bg_bgr=bg,
            shadow=shadow,
            glare=glare,
            glare_center=[cx, cy],
            direction="x" if axis is x else "y",
            reverse=reverse,
        )
        jpeg = r.randint(64, 87)
        noise = u(0.8, 2.7)
        sigma = u(0.25, 0.82)
        if severe:
            sigma = u(1.05, 2.25)
            noise = u(2.5, 6.8)
            jpeg = r.randint(28, 60)
            contrast = u(0.35, 0.65)
            out = cv2.convertScaleAbs(out, alpha=contrast, beta=70)
            params["contrast"] = contrast
            for _ in range(r.randint(1, 3)):
                x, y = r.randint(w // 10, 3 * w // 4), r.randint(h // 8, 4 * h // 5)
                a, b = min(w, x + r.randint(w // 9, w // 3)), min(h, y + r.randint(16, 95))
                c = r.choice([53, 164, 200])
                cv2.rectangle(out, (x, y), (a, b), (c, c, c), -1)
                params["occlusions"].append(dict(rect=[x, y, a, b], color=c))
    if quality == "low":
        scale = u(0.39, 0.69)
        size = (round(w * scale), round(h * scale))
        out = cv2.resize(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
        fax = r.random() < 0.32
        if fax:
            out = cv2.threshold(out, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        first = r.randint(13, 38)
        out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, first])[1], 0)
        mat[0, 0] = size[0] / w
        mat[1, 1] = size[1] / h
        jpeg = r.randint(24, 50)
        params.update(fax=fax, first_jpeg_quality=first, grayscale=True, scale=scale)
    if sigma:
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    if noise:
        cv2.setRNGSeed(seed % 2147483647)
        grain = np.empty(out.shape[:2], dtype=np.int16)
        cv2.randn(grain, 0, noise)
        if out.ndim == 3:
            grain = cv2.merge([grain] * 3)
        out = cv2.add(out, grain, dtype=cv2.CV_8U)
    params.update(
        homography=mat.tolist(),
        sigma=sigma,
        noise_std=noise,
        jpeg_quality=jpeg,
        height=out.shape[0],
        width=out.shape[1],
    )
    if jpeg:
        payload = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1]
    else:
        payload = cv2.imencode(".png", out, [cv2.IMWRITE_PNG_COMPRESSION, 2])[1]
    return payload.tobytes(), params


def geometry(doc, p):
    # Shared indexing with words, lines and entities in documents.jsonl.
    result = {}
    for group in ("words", "entities", "lines", "blocks"):
        polys = project([a["bbox"] for a in doc[group]], p["homography"])
        occluded = []
        unreadable = []
        for i, poly in enumerate(polys):
            xx, yy = zip(*poly)
            left, top, right, bottom = min(xx), min(yy), max(xx), max(yy)
            if min(left, top) < 0 or right > p["width"] or bottom > p["height"] or bottom - top < 6:
                unreadable.append(i)
            for item in p["occlusions"]:
                x, y, a, b = item["rect"]
                if left < a and right > x and top < b and bottom > y:
                    occluded.append(i)
                    if left >= x and right <= a and top >= y and bottom <= b:
                        unreadable.append(i)
        result[group] = dict(
            quads=polys, occluded=sorted(set(occluded)), unreadable=sorted(set(unreadable))
        )
    return result

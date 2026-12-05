"""Чтение видео и анализ движения. Здесь нет обучения или разметки игроков."""

from pathlib import Path

import cv2
import numpy as np


def _validate_bgr_pair(previous, current):
    prev_arr = np.asarray(previous)
    curr_arr = np.asarray(current)
    if (
        prev_arr.ndim != 3
        or curr_arr.ndim != 3
        or prev_arr.shape != curr_arr.shape
        or prev_arr.shape[2] != 3
    ):
        raise ValueError("Ожидаются два BGR-кадра одинаковой формы [H, W, 3]")
    return prev_arr, curr_arr


def read_frames(path, stride=2, width=640, max_frames=None):
    """Последовательно читать видео, не загружая его целиком в память.

    Аргументы:
        path (str | Path): путь к видео.
        stride (int): выдавать каждый stride-й исходный кадр, начиная с 0.
        width (int): ширина результата; высоту менять пропорционально.
        max_frames (int | None): предел числа выданных кадров.

    Генерирует:
        dict: frame — исходный номер; time_s = frame / исходный FPS;
            image — уменьшенный BGR-кадр uint8 [H, W, 3].

    Используйте cv2.VideoCapture. Для недоступного видео и неположительных
    параметров вызывайте ValueError. Освобождайте видео в finally, в том
    числе если вызывающий код завершил генератор через close().
    """
    if not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0:
        raise ValueError("stride должен быть положительным целым числом")
    if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
        raise ValueError("width должен быть положительным целым числом")
    if max_frames is not None and (
        not isinstance(max_frames, int)
        or isinstance(max_frames, bool)
        or max_frames <= 0
    ):
        raise ValueError("max_frames должен быть положительным целым числом или None")

    video_path = Path(path)

    if not video_path.exists():
        raise ValueError(f"Видео не найдено: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS))

    if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError(f"Не удалось открыть видео или некорректный FPS: {video_path}")

    def _generator():
        frame_idx = 0
        yielded = 0
        try:
            while True:
                if max_frames is not None and yielded >= max_frames:
                    break

                ok, frame = cap.read()

                if not ok:
                    break

                if frame_idx % stride == 0:
                    h, w = frame.shape[:2]
                    new_h = max(1, int(round(h * width / w)))

                    if w != width or h != new_h:
                        interp = cv2.INTER_AREA if width < w else cv2.INTER_LINEAR
                        resized = cv2.resize(
                            frame, (width, new_h), interpolation=interp
                        )
                    else:
                        resized = frame.copy()
                    yield {
                        "frame": frame_idx,
                        "time_s": frame_idx / fps,
                        "image": np.ascontiguousarray(resized, dtype=np.uint8),
                    }

                    yielded += 1

                frame_idx += 1
        finally:
            cap.release()

    return _generator()


def motion_mask(previous, current, threshold=25, min_area=25):
    """Выделить изменившиеся пиксели между двумя кадрами.

    Аргументы:
        previous, current (np.ndarray): BGR-кадры одинаковой формы.
        threshold (int): порог абсолютной разности яркости, от 0 до 255.
        min_area (int): минимальная площадь связной области в пикселях.

    Возвращает:
        np.ndarray: маска uint8 [H, W] со значениями 0 и 255.

    Переведите кадры в grayscale, примените absdiff и порог > threshold.
    Удалите области с площадью < min_area (связность 8). Кадры не меняйте.
    """
    prev_arr, curr_arr = _validate_bgr_pair(previous, current)

    prev_gray = cv2.cvtColor(prev_arr, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_arr, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(prev_gray, curr_gray)
    binary = (diff > threshold).astype(np.uint8)

    if min_area <= 1:
        return (binary * 255).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    cleaned = np.zeros_like(binary, dtype=np.uint8)

    for label in range(1, num_labels):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == label] = 255

    return cleaned


def dense_flow(previous, current):
    """Рассчитать плотный оптический поток между двумя кадрами.

    Аргументы:
        previous, current (np.ndarray): BGR-кадры одинаковой формы.

    Возвращает:
        np.ndarray: float32 [H, W, 2], смещение dx, dy в пикселях за шаг.

    Используйте cv2.calcOpticalFlowFarneback по grayscale. Параметры можно
    выбрать самостоятельно; единица результата — не метры в секунду.
    """
    prev_arr, curr_arr = _validate_bgr_pair(previous, current)
    prev_gray = cv2.cvtColor(prev_arr, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_arr, cv2.COLOR_BGR2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )

    return flow.astype(np.float32, copy=False)


def summarize_motion(mask, flow, delta_s):
    """Перевести смещения в скорость и кратко описать движение кадра.

    Аргументы:
        mask (np.ndarray): маска [H, W], ненулевые пиксели считаются движущимися.
        flow (np.ndarray): смещения [H, W, 2] в пикселях за шаг.
        delta_s (float): положительное время между кадрами, в секундах.

    Возвращает:
        dict: moving_fraction — доля ненулевой маски; median_speed_px_s —
            медиана нормы flow / delta_s только по ненулевой маске.
            Если маска пуста, оба значения равны 0.

    При неверных формах, NaN/Inf или неположительном delta_s — ValueError.
    """
    mask_arr = np.asarray(mask)
    flow_arr = np.asarray(flow, dtype=np.float64)

    if (
        isinstance(delta_s, bool)
        or not isinstance(delta_s, (int, float, np.floating, np.integer))
        or not np.isfinite(delta_s)
        or float(delta_s) <= 0
    ):
        raise ValueError("delta_s должен быть положительным конечным числом")

    if (
        mask_arr.ndim != 2
        or flow_arr.ndim != 3
        or flow_arr.shape[:2] != mask_arr.shape
        or flow_arr.shape[2] != 2
    ):
        raise ValueError("Неверные формы mask и flow")

    if not np.isfinite(mask_arr).all() or not np.isfinite(flow_arr).all():
        raise ValueError("mask и flow не должны содержать NaN или Inf")

    moving = mask_arr != 0
    if moving.size == 0 or not np.any(moving):
        return {"moving_fraction": 0.0, "median_speed_px_s": 0.0}

    moving_fraction = float(np.mean(moving))
    speeds = np.linalg.norm(flow_arr[moving], axis=-1) / float(delta_s)
    median_speed_px_s = float(np.median(speeds))

    return {
        "moving_fraction": moving_fraction,
        "median_speed_px_s": median_speed_px_s,
    }

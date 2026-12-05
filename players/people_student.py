"""Часть 2: сравните признаки внешности и подключите DeepSORT.

Реализуйте три функции. Загрузка данных, метрики и видео уже готовы.
После базового запуска исследуйте ошибки и проверьте своё улучшение.
"""

import math

import numpy as np
from deep_sort_realtime.deep_sort.detection import Detection
from deep_sort_realtime.deep_sort.nn_matching import NearestNeighborDistanceMetric
from deep_sort_realtime.deep_sort.tracker import Tracker
from scipy.optimize import linear_sum_assignment

from players.people_metrics import iou


def _validate_and_normalize(matrix, name):
    arr = np.asarray(matrix, dtype=np.float64)

    if arr.ndim != 2:
        raise ValueError(f"{name} должен быть двумерным массивом")
    elif arr.shape[1] == 0:
        raise ValueError(f"{name} должен иметь ненулевую размерность признаков")
    elif not np.isfinite(arr).all():
        raise ValueError(f"{name} не должен содержать nan или inf")
    elif arr.shape[0] == 0:
        return arr.copy()

    norms = np.linalg.norm(arr, axis=1, keepdims=True)

    if np.any(norms <= 0.0):
        raise ValueError(f"{name} содержит нулевой вектор")

    return arr / norms


def cosine_distances(queries, gallery):
    """Вычислить косинусные расстояния между запросами и образцами.

    Аргументы:
        queries (np.ndarray): признаки запросов [Q, D].
        gallery (np.ndarray): признаки известных образцов [G, D].

    Возвращает:
        np.ndarray: расстояния [Q, G] от 0 до 2; меньше — больше сходство.

    Нормализуйте векторы, не меняя входные массивы. Нулевой вектор,
    NaN/Inf или неверная размерность должны вызывать ValueError.
    Пустые Q и G допустимы: сохраните форму результата [Q, G].
    """
    q_norm = _validate_and_normalize(queries, "queries")
    g_norm = _validate_and_normalize(gallery, "gallery")

    if q_norm.shape[1] != g_norm.shape[1]:
        raise ValueError("Размерности признаков queries и gallery не совпадают")
    elif q_norm.shape[0] == 0 or g_norm.shape[0] == 0:
        return np.empty((q_norm.shape[0], g_norm.shape[0]), dtype=np.float64)

    sim = q_norm @ g_norm.T
    dist = 1.0 - sim

    return np.clip(dist, 0.0, 2.0)


def identify_people(queries, gallery, gallery_ids, threshold=0.3):
    """Найти ближайший известный образец или ответить «неизвестно».

    Аргументы:
        queries (np.ndarray): признаки запросов [Q, D].
        gallery (np.ndarray): признаки образцов [G, D].
        gallery_ids (np.ndarray): целочисленные ID образцов [G].
        threshold (float): наибольшее допустимое расстояние.

    Возвращает:
        np.ndarray: целочисленные ID [Q]. Если ближайшее расстояние больше
            threshold или gallery пуста, верните -1 для этого запроса.

    Используйте cosine_distances. При равных расстояниях выбирайте
    первый образец. Правильные ID запросов этой функции неизвестны.
    """
    g_ids = np.asarray(gallery_ids)
    dist = cosine_distances(queries, gallery)

    q_count = dist.shape[0]

    if q_count == 0:
        return np.empty((0,), dtype=np.int64)
    if dist.shape[1] == 0:
        return np.full((q_count,), -1, dtype=np.int64)

    best_idx = np.argmin(dist, axis=1)
    best_dist = dist[np.arange(q_count), best_idx]
    result = np.full((q_count,), -1, dtype=np.int64)
    matched = best_dist <= float(threshold)
    result[matched] = g_ids[best_idx[matched]].astype(np.int64)

    return result


def _compute_stride(frames):
    if len(frames) > 1:
        diffs = np.diff(frames)
        positive = diffs[diffs > 0]

        if len(positive):
            return int(np.min(positive))

    return 2


def _group_detections_by_frame(det_frame):
    by_frame = {}

    for idx, f in enumerate(det_frame):
        by_frame.setdefault(int(f), []).append(idx)

    return by_frame


def _sanitize_bbox(box):
    arr = np.asarray(box, dtype=np.float64)

    if arr.shape != (4,) or not np.isfinite(arr).all():
        return None
    elif arr[2] <= arr[0] or arr[3] <= arr[1]:
        return None

    return [float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])]


def track_with_deepsort(data, fps, max_age_s=1.0, cosine_threshold=0.3):
    """Сопроводить людей по готовым детекциям и признакам внешности.

    Аргументы:
        data (dict): frames — все шаги; det_frame — кадр каждой детекции;
            bbox [N, 4] — рамки xyxy; confidence [N] — уверенность;
            embeddings [N, 512] — признаки внешности.
        fps (float): частота исходного видео, до прореживания кадров.
        max_age_s (float): время ожидания трека без наблюдений, в секундах.
        cosine_threshold (float): порог сопоставления по внешности.

    Возвращает:
        list[dict]: по одному элементу {frame, time_s, tracks} на шаг.
            Формат каждого трека с примером приведён в docs/API.md.

    Используйте библиотеку deep-sort-realtime с внешними признаками.
    Выполняйте predict/update и на пустых шагах. Шаг кадров получите
    из frames (для единственного кадра примите 2). Время ожидания
    в шагах: ceil(max_age_s * fps / шаг). Разметка в data не передаётся.
    """
    frames = np.asarray(data["frames"], dtype=np.int64)
    if len(frames) == 0:
        return []

    det_frame = np.asarray(data["det_frame"], dtype=np.int64)
    bboxes = np.asarray(data["bbox"], dtype=np.float64)
    confidences = np.asarray(data["confidence"], dtype=np.float64)
    embeddings = np.asarray(data["embeddings"], dtype=np.float64)

    stride = _compute_stride(frames)
    max_age = max(1, int(math.ceil(float(max_age_s) * float(fps) / stride)))

    metric = NearestNeighborDistanceMetric("cosine", float(cosine_threshold), 50)
    tracker = Tracker(
        metric,
        max_iou_distance=0.7,
        max_age=max_age,
        n_init=3,
    )

    by_frame = _group_detections_by_frame(det_frame)
    rows = []

    for frame_val in frames:
        f = int(frame_val)
        indices = by_frame.get(f, [])
        detections = []

        for idx in indices:
            x1, y1, x2, y2 = bboxes[idx]
            w = x2 - x1
            h = y2 - y1

            if w <= 0 or h <= 0:
                continue

            tlwh = np.array([x1, y1, w, h], dtype=np.float64)
            feat = np.asarray(embeddings[idx], dtype=np.float32)
            detections.append(
                Detection(tlwh, float(confidences[idx]), feat, others=int(idx))
            )

        tracker.predict()
        tracker.update(detections)

        frame_tracks = []
        for track in tracker.tracks:

            if track.is_deleted():
                continue

            missed = int(track.time_since_update)
            observed = missed == 0
            det_idx = (
                int(track.others) if (observed and track.others is not None) else None
            )

            box = _sanitize_bbox(track.to_tlbr())
            if observed and box is None and det_idx is not None:
                box = _sanitize_bbox(bboxes[det_idx])

            frame_tracks.append(
                {
                    "track_id": str(track.track_id),
                    "bbox": box,
                    "confirmed": bool(track.is_confirmed()),
                    "observed": bool(observed),
                    "missed_steps": missed,
                    "detection_index": det_idx,
                }
            )

        rows.append(
            {
                "frame": f,
                "time_s": float(f / float(fps)),
                "tracks": frame_tracks,
            }
        )

    return rows


def track_with_iou(data, fps, max_age_s=0.5, iou_threshold=0.3):
    """Реализовать простой трекер без признаков внешности и фильтра Калмана.

    Аргументы:
        data (dict): тот же формат детекций, что у track_with_deepsort.
        fps (float): частота исходного видео.
        max_age_s (float): срок хранения трека после последней детекции.
        iou_threshold (float): минимальное IoU для допустимого сопоставления.

    Возвращает:
        list[dict]: тот же формат кадров и треков, что у DeepSORT.

    Сопоставляйте последние рамки и текущие детекции один-к-одному по IoU.
    Можно использовать жадный выбор или scipy.linear_sum_assignment.
    Несопоставленная детекция создаёт новый ID. Просроченный трек удаляется
    до сопоставления; номера не переиспользуются. Пока трек ждёт наблюдения,
    сохраняйте последнюю рамку и observed=False. Все треки confirmed=True
    с создания. Признаки embeddings не используйте. IoU можно взять из
    players/people_metrics.py. Обработайте также пустые шаги и пустое видео.
    """
    frames = np.asarray(data["frames"], dtype=np.int64)
    if len(frames) == 0:
        return []

    det_frame = np.asarray(data["det_frame"], dtype=np.int64)
    bboxes = np.asarray(data["bbox"], dtype=np.float64)

    stride = _compute_stride(frames)
    max_age = max(1, int(math.ceil(float(max_age_s) * float(fps) / stride)))

    by_frame = _group_detections_by_frame(det_frame)
    active_tracks = []
    next_id = 1
    rows = []

    for step, frame_val in enumerate(frames):
        f = int(frame_val)

        active_tracks = [
            tr for tr in active_tracks if (step - tr["last_seen_step"]) <= max_age
        ]

        det_indices = [
            idx
            for idx in by_frame.get(f, [])
            if _sanitize_bbox(bboxes[idx]) is not None
        ]

        matched_track_to_det = {}
        matched_dets = set()

        if active_tracks and det_indices:
            track_boxes = np.asarray(
                [tr["bbox"] for tr in active_tracks], dtype=np.float64
            )
            det_boxes = np.asarray(
                [bboxes[idx] for idx in det_indices], dtype=np.float64
            )
            iou_mat = iou(track_boxes, det_boxes)
            row_ind, col_ind = linear_sum_assignment(-iou_mat)

            for r_i, c_i in zip(row_ind, col_ind):
                if iou_mat[r_i, c_i] >= float(iou_threshold):
                    matched_track_to_det[r_i] = det_indices[c_i]
                    matched_dets.add(det_indices[c_i])

        frame_tracks = []
        for idx_tr, tr in enumerate(active_tracks):
            if idx_tr in matched_track_to_det:
                det_idx = matched_track_to_det[idx_tr]
                tr["bbox"] = _sanitize_bbox(bboxes[det_idx])
                tr["last_seen_step"] = step
                frame_tracks.append(
                    {
                        "track_id": str(tr["id"]),
                        "bbox": tr["bbox"],
                        "confirmed": True,
                        "observed": True,
                        "missed_steps": 0,
                        "detection_index": int(det_idx),
                    }
                )
            else:
                missed = step - tr["last_seen_step"]
                frame_tracks.append(
                    {
                        "track_id": str(tr["id"]),
                        "bbox": tr["bbox"],
                        "confirmed": True,
                        "observed": False,
                        "missed_steps": int(missed),
                        "detection_index": None,
                    }
                )

        for det_idx in det_indices:

            if det_idx in matched_dets:
                continue

            box = _sanitize_bbox(bboxes[det_idx])
            new_tr = {
                "id": next_id,
                "bbox": box,
                "last_seen_step": step,
            }
            active_tracks.append(new_tr)
            frame_tracks.append(
                {
                    "track_id": str(next_id),
                    "bbox": box,
                    "confirmed": True,
                    "observed": True,
                    "missed_steps": 0,
                    "detection_index": int(det_idx),
                }
            )
            next_id += 1

        rows.append(
            {
                "frame": f,
                "time_s": float(f / float(fps)),
                "tracks": frame_tracks,
            }
        )

    return rows


def player_statistics(rows, fps, image_size, grid_size=(12, 8)):
    """Рассчитать движение и карту посещений отдельно для каждого ID.

    Аргументы:
        rows (list[dict]): полная последовательность выходов трекера.
        fps (float): частота обработанных шагов (частота кеша, не исходника).
        image_size (tuple): ширина и высота исходного кадра в пикселях.
        grid_size (tuple): число столбцов и строк тепловой карты.

    Возвращает:
        dict: ключ — строковый ID; значение — словарь с observed_frames,
            observed_time_s, distance_px, mean_speed_px_s, max_speed_px_s
            и heatmap — список строк счётчиков посещений [строки, столбцы].

    Учитывайте только confirmed=True, observed=True и bbox не None.
    Положение — середина нижней стороны bbox. Время наблюдения равно
    observed_frames / fps. Путь и скорости считайте только между соседними
    шагами с наблюдением того же ID: через пропуски не соединяйте.
    Средняя скорость = суммарный путь / время этих соседних интервалов;
    без интервалов скорость 0. Для карты ограничьте точку границами кадра.
    Это статистика в плоскости изображения, не физические метры на площадке.
    """
    width, height = float(image_size[0]), float(image_size[1])
    cols, grid_rows = int(grid_size[0]), int(grid_size[1])
    if fps <= 0 or width <= 0 or height <= 0 or cols <= 0 or grid_rows <= 0:
        raise ValueError(
            "Параметры fps, image_size и grid_size должны быть положительными"
        )

    stats = {}

    for step, row in enumerate(rows):
        t = float(row["time_s"])

        for tr in row["tracks"]:

            if (
                not tr.get("confirmed")
                or not tr.get("observed")
                or tr.get("bbox") is None
            ):
                continue

            tid = str(tr["track_id"])
            x1, y1, x2, y2 = tr["bbox"]
            px = 0.5 * (float(x1) + float(x2))
            py = float(y2)

            if tid not in stats:
                stats[tid] = {
                    "observed_frames": 0,
                    "distance_px": 0.0,
                    "adj_time_s": 0.0,
                    "max_speed_px_s": 0.0,
                    "heatmap": np.zeros((grid_rows, cols), dtype=np.int64),
                    "last_step": None,
                    "last_time": None,
                    "last_pos": None,
                }

            entry = stats[tid]
            entry["observed_frames"] += 1

            cx = min(max(px, 0.0), width - 1e-9)
            cy = min(max(py, 0.0), height - 1e-9)
            col_idx = min(cols - 1, max(0, int(cx / width * cols)))
            row_idx = min(grid_rows - 1, max(0, int(cy / height * grid_rows)))
            entry["heatmap"][row_idx, col_idx] += 1

            if entry["last_step"] is not None and step == entry["last_step"] + 1:
                dt = t - entry["last_time"]

                if dt > 0:
                    dx = px - entry["last_pos"][0]
                    dy = py - entry["last_pos"][1]
                    dist = math.hypot(dx, dy)
                    speed = dist / dt
                    entry["distance_px"] += dist
                    entry["adj_time_s"] += dt

                    if speed > entry["max_speed_px_s"]:
                        entry["max_speed_px_s"] = speed

            entry["last_step"] = step
            entry["last_time"] = t
            entry["last_pos"] = (px, py)

    result = {}
    for tid, entry in stats.items():
        obs_frames = entry["observed_frames"]
        adj_time = entry["adj_time_s"]
        mean_speed = (entry["distance_px"] / adj_time) if adj_time > 0 else 0.0

        result[tid] = {
            "observed_frames": int(obs_frames),
            "observed_time_s": float(obs_frames / float(fps)),
            "distance_px": float(entry["distance_px"]),
            "mean_speed_px_s": float(mean_speed),
            "max_speed_px_s": float(entry["max_speed_px_s"]),
            "heatmap": entry["heatmap"].tolist(),
        }

    return result

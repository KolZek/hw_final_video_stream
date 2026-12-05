"""Часть 1: реализуйте функции для мяча, бросков и обучения модели.

Начните с track_ball и find_candidates, затем перейдите к обучению.
Загрузка данных, сохранение весов, оценка и видео уже готовы.
"""

import numpy as np
import torch
from torch import nn


class FrameBaseline(nn.Module):
    """Готовый пример: модель исхода по последнему кадру окна."""

    def __init__(self):
        """Создать небольшую сеть: 70 признаков → 32 числа → один logit."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(70, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features):
        """Преобразовать тензор [пачка, время, 70] в logits [пачка]."""
        last_frame = features[:, -1]
        return self.net(last_frame).squeeze(-1)


class TemporalOutcomeModel(nn.Module):
    """Модель исхода броска: последний кадр, среднее или GRU."""

    def __init__(self, kind="gru"):
        """Создать слои выбранной модели.

        Аргументы:
            kind (str): «last», «mean» или «gru». Для «last» можно
                использовать готовый FrameBaseline.
        """
        super().__init__()

        self.kind = kind

        if kind == "last":
            self.baseline = FrameBaseline()
        elif kind == "mean":
            self.proj = nn.Sequential(
                nn.Linear(70, 32),
                nn.ReLU(),
            )
            self.head = nn.Linear(32, 1)
        elif kind == "gru":
            self.proj = nn.Sequential(
                nn.Linear(70, 32),
                nn.ReLU(),
            )
            self.gru = nn.GRU(input_size=32, hidden_size=32, batch_first=True)
            self.head = nn.Linear(32, 1)

    def forward(self, features):
        """Вычислить исход для каждого окна.

        Аргументы:
            features (torch.Tensor): окна [пачка, время, 70].

        Возвращает:
            torch.Tensor: logits [пачка], без sigmoid.
        """
        if self.kind == "last":
            return self.baseline(features)

        if self.kind == "mean":
            h = self.proj(features).mean(dim=1)
            return self.head(h).squeeze(-1)

        h = self.proj(features)
        _, hidden = self.gru(h)

        return self.head(hidden[-1]).squeeze(-1)


def build_training_windows(features, time_s, attempts, length):
    """Собрать окна с известными исходами для обучения.

    Аргументы:
        features (np.ndarray): признаки [кадры, признаки], уже нормализованы.
        time_s (np.ndarray): время каждого шага в секундах.
        attempts (list[dict]): попытки с reference_time_s и outcome.
        length (int): число шагов в окне.

    Возвращает:
        tuple: X [окна, length, признаки] и y [окна], оба float32.
            made = 1, missed = 0; uncertain пропускается.

    Концы окон: range(length - 1, len(features), 2). Конец должен попасть
    в интервал [reference_time_s + 0.8, reference_time_s + 1.8].
    Если примеров нет, верните пустые массивы с теми же размерностями.
    """
    feats = np.asarray(features, dtype=np.float32)
    times = np.asarray(time_s, dtype=np.float64)
    feat_dim = feats.shape[1] if feats.ndim == 2 else 70

    if length < 1 or len(feats) < length:
        return (
            np.empty((0, length, feat_dim), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    known_intervals = []
    for attempt in attempts:
        outcome = attempt.get("outcome")

        if outcome == "made":
            label = 1.0
        elif outcome == "missed":
            label = 0.0
        else:
            continue

        ref_t = float(attempt["reference_time_s"])
        known_intervals.append((ref_t + 0.8, ref_t + 1.8, label))

    if not known_intervals:
        return (
            np.empty((0, length, feat_dim), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    x_list = []
    y_list = []
    for end in range(length - 1, len(feats), 2):
        t_end = times[end]
        for t_start, t_stop, label in known_intervals:
            if t_start <= t_end <= t_stop:
                x_list.append(feats[end - length + 1 : end + 1])
                y_list.append(label)
                break

    if not x_list:
        return (
            np.empty((0, length, feat_dim), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    return (
        np.asarray(x_list, dtype=np.float32),
        np.asarray(y_list, dtype=np.float32),
    )


def train_model(model, train_data, validation_data, config):
    """Обучить переданную модель на CPU и восстановить её лучшие веса.

    Аргументы:
        model (nn.Module): модель, которую нужно обучить.
        train_data (tuple): обучающие массивы (X, y).
        validation_data (tuple): проверочные массивы (X, y).
        config (dict): epochs — число эпох, lr — шаг обучения, seed.

    Возвращает:
        dict: curve — список {epoch, train_loss, validation_brier};
            best_epoch — номер лучшей эпохи, начиная с 1.

    Используйте BCEWithLogitsLoss. Лучшие веса выбирайте по минимальному
    validation Brier. Сохранять файлы здесь не нужно: это делает runner.
    """
    epochs = int(config.get("epochs", 120))
    lr = float(config.get("lr", 1e-3))
    seed = int(config.get("seed", 42))
    batch_size = int(config.get("batch_size", 64))
    patience = int(config.get("patience", 20))
    weight_decay = float(config.get("weight_decay", 1e-4))

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model.to("cpu")

    tx = torch.as_tensor(train_data[0], dtype=torch.float32, device="cpu")
    ty = torch.as_tensor(train_data[1], dtype=torch.float32, device="cpu")
    vx = torch.as_tensor(validation_data[0], dtype=torch.float32, device="cpu")
    vy = torch.as_tensor(validation_data[1], dtype=torch.float32, device="cpu")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_brier = float("inf")
    best_epoch = 1
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0
    curve = []
    n_train = len(tx)

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n_train)
        epoch_loss_sum = 0.0

        for start in range(0, n_train, batch_size):
            idx = order[start : start + batch_size]
            bx = tx[idx]
            by = ty[idx]

            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            epoch_loss_sum += float(loss.item()) * len(idx)

        train_loss = epoch_loss_sum / max(n_train, 1)

        model.eval()
        with torch.inference_mode():
            val_logits = model(vx)
            val_probs = torch.sigmoid(val_logits)
            val_brier = float(torch.mean((val_probs - vy) ** 2).item())

        curve.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_brier": val_brier,
            }
        )

        if val_brier < best_brier - 1e-7:
            best_brier = val_brier
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return {"curve": curve, "best_epoch": best_epoch}


def track_ball(detections, rim):
    """Сопроводить мяч фильтром Калмана, используя только доступное прошлое.

    Аргументы:
        detections (list): шаги (frame, time_s, объекты). Каждый объект —
            словарь с class_name, confidence и box = [x1, y1, x2, y2].
        rim (np.ndarray): прямоугольник кольца [x1, y1, x2, y2].

    Возвращает:
        list[dict]: по одному состоянию на шаг: frame, time_s, observed,
            x, y, vx, vy. Координаты — в пикселях, скорости — в пикселях/с.
            До появления состояния x, y, vx, vy равны None.

    Обработайте пропуски и выбросы. При прогнозе без принятого наблюдения
    observed = False. Входные данные не изменяйте.
    """
    rim_arr = np.asarray(rim, dtype=np.float64)
    rim_w = max(float(rim_arr[2] - rim_arr[0]), 1.0)

    H = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    I4 = np.eye(4, dtype=np.float64)

    meas_std = 0.15 * rim_w
    R = np.eye(2, dtype=np.float64) * (meas_std**2)
    accel_std = 25.0 * rim_w

    max_coast_s = 0.5
    min_conf = 0.2

    state = None  # [x, y, vx, vy]
    P = None
    prev_time = None
    last_obs_time = None

    rows = []
    for frame, time_s, dets in detections:
        t = float(time_s)
        dt = (t - prev_time) if prev_time is not None else 0.0
        prev_time = t

        if state is not None and dt > 0:
            F = np.array(
                [
                    [1.0, 0.0, dt, 0.0],
                    [0.0, 1.0, 0.0, dt],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            dt2 = dt * dt
            dt3 = dt2 * dt
            dt4 = dt2 * dt2
            q = accel_std**2
            Q = q * np.array(
                [
                    [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                    [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                    [0.5 * dt3, 0.0, dt2, 0.0],
                    [0.0, 0.5 * dt3, 0.0, dt2],
                ],
                dtype=np.float64,
            )
            state = F @ state
            P = F @ P @ F.T + Q

        ball_candidates = []
        for d in dets:
            if d.get("class_name") != "ball":
                continue

            conf = float(d.get("confidence", 0.0))

            if conf < min_conf:
                continue

            box = np.asarray(d["box"], dtype=np.float64)
            cx = 0.5 * (box[0] + box[2])
            cy = 0.5 * (box[1] + box[3])
            ball_candidates.append((conf, np.array([cx, cy], dtype=np.float64)))

        chosen_z = None
        if ball_candidates:
            if state is None:
                ball_candidates.sort(key=lambda item: item[0], reverse=True)
                chosen_z = ball_candidates[0][1]
            else:
                S = H @ P @ H.T + R
                S_inv = np.linalg.inv(S)
                max_euclid = max(2.5 * rim_w, 15.0 * rim_w * max(dt, 0.05))
                best_score = float("inf")

                for conf, z in ball_candidates:
                    innov = z - (H @ state)
                    euclid = float(np.linalg.norm(innov))
                    maha2 = float(innov.T @ S_inv @ innov)

                    if euclid <= max_euclid and maha2 <= 25.0:
                        if maha2 < best_score:
                            best_score = maha2
                            chosen_z = z

        observed = False
        if chosen_z is not None:
            if state is None:
                state = np.array([chosen_z[0], chosen_z[1], 0.0, 0.0], dtype=np.float64)
                P = np.diag(
                    [
                        (0.25 * rim_w) ** 2,
                        (0.25 * rim_w) ** 2,
                        (10.0 * rim_w) ** 2,
                        (10.0 * rim_w) ** 2,
                    ]
                )
            else:
                S = H @ P @ H.T + R
                K = P @ H.T @ np.linalg.inv(S)
                innov = chosen_z - (H @ state)
                state = state + K @ innov
                P = (I4 - K @ H) @ P

            observed = True
            last_obs_time = t
        elif state is not None and last_obs_time is not None:
            if (t - last_obs_time) > max_coast_s:
                state = None
                P = None

        if state is None:
            rows.append(
                {
                    "frame": int(frame),
                    "time_s": t,
                    "observed": False,
                    "x": None,
                    "y": None,
                    "vx": None,
                    "vy": None,
                }
            )
        else:
            rows.append(
                {
                    "frame": int(frame),
                    "time_s": t,
                    "observed": bool(observed),
                    "x": float(state[0]),
                    "y": float(state[1]),
                    "vx": float(state[2]),
                    "vy": float(state[3]),
                }
            )

    return rows


def find_candidates(tracks, rim):
    """Найти попытки броска по движению мяча около кольца.

    Аргументы:
        tracks (list[dict]): состояния из track_ball.
        rim (np.ndarray): прямоугольник кольца [x1, y1, x2, y2].

    Возвращает:
        list[float]: возрастающие времена кандидатов в секундах.
            Используйте время наблюдаемого кадра, без интерполяции назад.

    Подавляйте повторы. Правило пересечения и численные параметры
    для базового сравнения описаны в docs/API.md.
    """
    rim_arr = np.asarray(rim, dtype=np.float64)
    rim_w = float(rim_arr[2] - rim_arr[0])
    rim_cx = 0.5 * float(rim_arr[0] + rim_arr[2])
    line_y = float(rim_arr[1]) - 0.5 * rim_w
    x_margin = 1.5 * rim_w
    cooldown_s = 1.2

    candidates = []
    prev_y = None
    last_candidate_t = -float("inf")

    for row in tracks:
        x = row["x"]
        y = row["y"]

        if x is None or y is None:
            prev_y = None
            continue

        t = float(row["time_s"])

        if (
            prev_y is not None
            and prev_y < line_y <= y
            and abs(x - rim_cx) <= x_margin
            and (t - last_candidate_t) >= cooldown_s
        ):
            candidates.append(t)
            last_candidate_t = t

        prev_y = y

    return candidates

"""
Parmak sayısına göre webcam efektleri.

Tek el algılanır; 1–5 parmak için farklı görsel efektler uygulanır.
Çıkmak için 'q' tuşuna basın.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from hand_tracker import create_hands_detector

# ---------------------------------------------------------------------------
# Ayarlar
# ---------------------------------------------------------------------------

CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MAX_HANDS = 1
STABLE_FRAMES = 3  # Aynı parmak sayısı kaç kare üst üste gelmeli

# MediaPipe el landmark indeksleri
THUMB_TIP, THUMB_IP = 4, 3
INDEX_TIP, INDEX_PIP = 8, 6
MIDDLE_TIP, MIDDLE_PIP = 12, 10
RING_TIP, RING_PIP = 16, 14
PINKY_TIP, PINKY_PIP = 20, 18

FINGER_PAIRS = [
    (INDEX_TIP, INDEX_PIP),
    (MIDDLE_TIP, MIDDLE_PIP),
    (RING_TIP, RING_PIP),
    (PINKY_TIP, PINKY_PIP),
]

MODE_NAMES = {
    0: "El gösterin",
    1: "Siyah-Beyaz",
    2: "Gülen Yüzler",
    3: "Yıldızlar",
    4: "Disco Topu",
    5: "Kalpler",
}

HEART_COLORS = [
    (0, 0, 255),    # kırmızı (BGR)
    (180, 105, 255),  # pembe
    (0, 0, 220),
    (200, 130, 255),
]

STAR_COLORS = [
    (0, 255, 255),
    (255, 255, 0),
    (255, 200, 100),
    (200, 255, 255),
]


# ---------------------------------------------------------------------------
# Parmak sayma
# ---------------------------------------------------------------------------


def count_fingers(landmarks, handedness: str) -> int:
    """
    MediaPipe landmark listesinden açık parmak sayısını hesaplar.

    Başparmak: el yönüne göre yatay konum.
    Diğer parmaklar: uç nokta (TIP) bilekten yukarıdaysa açık sayılır.
    """
    lm = landmarks.landmark
    count = 0

    if handedness == "Right":
        if lm[THUMB_TIP].x > lm[THUMB_IP].x:
            count += 1
    else:
        if lm[THUMB_TIP].x < lm[THUMB_IP].x:
            count += 1

    for tip_id, pip_id in FINGER_PAIRS:
        if lm[tip_id].y < lm[pip_id].y:
            count += 1

    return count


# ---------------------------------------------------------------------------
# Efekt durumu
# ---------------------------------------------------------------------------


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    size: float
    color: tuple[int, int, int]
    life: float = 1.0


@dataclass
class EffectState:
    """Animasyonlu efektlerin durumunu tutar."""

    smileys: list[Particle] = field(default_factory=list)
    stars: list[Particle] = field(default_factory=list)
    hearts: list[Particle] = field(default_factory=list)
    disco_angle: float = 0.0
    last_spawn: float = 0.0
    active_mode: int = 0

    def on_mode_change(self, mode: int) -> None:
        if mode != self.active_mode:
            if mode != 2:
                self.smileys.clear()
            if mode != 3:
                self.stars.clear()
            if mode != 5:
                self.hearts.clear()
            self.last_spawn = 0.0
            self.active_mode = mode


# ---------------------------------------------------------------------------
# Çizim yardımcıları
# ---------------------------------------------------------------------------


def draw_smiley(frame: np.ndarray, cx: int, cy: int, radius: int) -> None:
    yellow = (0, 220, 255)
    black = (20, 20, 20)
    cv2.circle(frame, (cx, cy), radius, yellow, -1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), radius, black, 2, cv2.LINE_AA)
    eye_off = radius // 3
    eye_r = max(3, radius // 6)
    cv2.circle(frame, (cx - eye_off, cy - eye_off), eye_r, black, -1, cv2.LINE_AA)
    cv2.circle(frame, (cx + eye_off, cy - eye_off), eye_r, black, -1, cv2.LINE_AA)
    cv2.ellipse(
        frame,
        (cx, cy + radius // 5),
        (radius // 2, radius // 3),
        0, 0, 180,
        black, 2, cv2.LINE_AA,
    )


def draw_star(frame: np.ndarray, cx: int, cy: int, size: int, color: tuple[int, int, int]) -> None:
    points = []
    for i in range(10):
        angle = math.pi / 2 + i * math.pi / 5
        r = size if i % 2 == 0 else size // 2
        px = int(cx + r * math.cos(angle))
        py = int(cy - r * math.sin(angle))
        points.append([px, py])
    pts = np.array(points, dtype=np.int32)
    cv2.fillPoly(frame, [pts], color, lineType=cv2.LINE_AA)
    cv2.polylines(frame, [pts], True, (255, 255, 255), 1, cv2.LINE_AA)


def draw_heart(frame: np.ndarray, cx: int, cy: int, size: int, color: tuple[int, int, int]) -> None:
    s = max(4, size)
    cv2.circle(frame, (cx - s // 3, cy - s // 6), s // 2, color, -1, cv2.LINE_AA)
    cv2.circle(frame, (cx + s // 3, cy - s // 6), s // 2, color, -1, cv2.LINE_AA)
    pts = np.array([[cx - s, cy], [cx + s, cy], [cx, cy + s]], dtype=np.int32)
    cv2.fillConvexPoly(frame, pts, color, lineType=cv2.LINE_AA)


def draw_disco_ball(frame: np.ndarray, cx: int, cy: int, radius: int, angle: float) -> None:
    for i in range(12):
        beam_angle = angle + i * (2 * math.pi / 12)
        x2 = int(cx + math.cos(beam_angle) * radius * 2.5)
        y2 = int(cy + math.sin(beam_angle) * radius * 2.5)
        hue = (i * 25 + int(angle * 40)) % 180
        color = cv2.cvtColor(
            np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR
        )[0][0].tolist()
        cv2.line(frame, (cx, cy), (x2, y2), color, 2, cv2.LINE_AA)

    cv2.circle(frame, (cx, cy), radius, (200, 200, 220), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), radius, (80, 80, 100), 2, cv2.LINE_AA)

    tiles = 8
    for row in range(tiles):
        for col in range(tiles):
            t_angle = angle + (row + col) * 0.4
            tx = cx + int(math.cos(t_angle) * (col - tiles / 2) * (radius / tiles) * 1.2)
            ty = cy + int(math.sin(t_angle) * (row - tiles / 2) * (radius / tiles) * 1.2)
            if (tx - cx) ** 2 + (ty - cy) ** 2 > (radius - 4) ** 2:
                continue
            shade = 40 + (row * 30 + col * 20 + int(angle * 50)) % 180
            tile_color = (shade, shade + 40, 255)
            cv2.rectangle(frame, (tx - 3, ty - 3), (tx + 3, ty + 3), tile_color, -1, cv2.LINE_AA)

    cv2.circle(frame, (cx - radius // 3, cy - radius // 3), radius // 5, (255, 255, 255), -1, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, finger_count: int, fps: float) -> None:
    mode_name = MODE_NAMES.get(finger_count, "El gösterin")
    lines = [
        f"Parmak: {finger_count if finger_count else '-'}",
        f"Mod: {mode_name}",
        f"FPS: {fps:.1f}",
        "Cikis: q",
    ]
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (280, 110), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)
    for i, text in enumerate(lines):
        cv2.putText(
            frame, text, (16, 32 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
        )


# ---------------------------------------------------------------------------
# Mod efektleri
# ---------------------------------------------------------------------------


def apply_grayscale(frame: np.ndarray) -> None:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame[:] = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _spawn_particle(w: int, h: int, margin: int, size_range: tuple[int, int],
                    colors: list[tuple[int, int, int]], speed: float) -> Particle:
    return Particle(
        x=random.randint(margin, w - margin),
        y=random.randint(margin, h - margin),
        vx=random.uniform(-speed, speed),
        vy=random.uniform(-speed, speed),
        size=random.randint(*size_range),
        color=random.choice(colors),
        life=random.uniform(2.5, 5.0),
    )


def _update_particles(particles: list[Particle], frame: np.ndarray,
                      w: int, h: int, margin: int,
                      draw_fn, spawn_interval: float, max_count: int,
                      size_range: tuple[int, int],
                      colors: list[tuple[int, int, int]],
                      speed: float, state: EffectState) -> None:
    now = time.time()
    if now - state.last_spawn > spawn_interval and len(particles) < max_count:
        particles.append(_spawn_particle(w, h, margin, size_range, colors, speed))
        state.last_spawn = now

    alive = []
    for p in particles:
        p.x += p.vx
        p.y += p.vy
        p.life -= 0.016
        if margin < p.x < w - margin and margin < p.y < h - margin and p.life > 0:
            alive.append(p)
            draw_fn(frame, int(p.x), int(p.y), int(p.size), p.color)
    particles[:] = alive


def apply_smiley_effect(frame: np.ndarray, state: EffectState) -> None:
    h, w = frame.shape[:2]

    def draw_smiley_colored(f, cx, cy, size, _color):
        draw_smiley(f, cx, cy, size)

    _update_particles(
        state.smileys, frame, w, h, 40,
        draw_smiley_colored, 0.35, 14, (22, 42),
        [(0, 0, 0)], 1.2, state,
    )


def apply_star_effect(frame: np.ndarray, state: EffectState) -> None:
    h, w = frame.shape[:2]
    _update_particles(
        state.stars, frame, w, h, 30,
        draw_star, 0.30, 18, (12, 28),
        STAR_COLORS, 1.4, state,
    )


def apply_heart_effect(frame: np.ndarray, state: EffectState) -> None:
    h, w = frame.shape[:2]
    _update_particles(
        state.hearts, frame, w, h, 20,
        draw_heart, 0.22, 25, (8, 18),
        HEART_COLORS, 1.8, state,
    )


def apply_disco_effect(frame: np.ndarray, state: EffectState) -> None:
    h, w = frame.shape[:2]
    state.disco_angle += 0.06
    cx, cy = w // 2, h // 2
    radius = min(w, h) // 6
    draw_disco_ball(frame, cx, cy, radius, state.disco_angle)

    # Ek küçük disko topları
    for i, scale in enumerate((0.45, 0.35, 0.30)):
        ox = int(w * (0.2 + 0.25 * i))
        oy = int(h * (0.25 + 0.15 * (i % 2)))
        draw_disco_ball(frame, ox, oy, int(radius * scale), state.disco_angle + i)


def apply_effect(frame: np.ndarray, finger_count: int, state: EffectState) -> None:
    state.on_mode_change(finger_count)

    if finger_count == 1:
        apply_grayscale(frame)
    elif finger_count == 2:
        apply_smiley_effect(frame, state)
    elif finger_count == 3:
        apply_star_effect(frame, state)
    elif finger_count == 4:
        apply_disco_effect(frame, state)
    elif finger_count == 5:
        apply_heart_effect(frame, state)


# ---------------------------------------------------------------------------
# Ana döngü
# ---------------------------------------------------------------------------


class FingerStabilizer:
    """Parmak sayısını titremeden sabitler."""

    def __init__(self, required_frames: int = STABLE_FRAMES):
        self.required_frames = required_frames
        self._candidate = 0
        self._stable = 0
        self._counter = 0

    def update(self, raw_count: int) -> int:
        if raw_count == self._candidate:
            self._counter += 1
        else:
            self._candidate = raw_count
            self._counter = 1

        if self._counter >= self.required_frames:
            self._stable = self._candidate
        return self._stable


def draw_hand_skeleton(frame: np.ndarray, landmarks, connections) -> None:
    h, w = frame.shape[:2]
    points = [
        (int(lm.x * w), int(lm.y * h))
        for lm in landmarks.landmark
    ]
    for conn in connections:
        if hasattr(conn, "start"):
            start_idx, end_idx = conn.start, conn.end
        else:
            start_idx, end_idx = conn
        cv2.line(frame, points[start_idx], points[end_idx], (0, 255, 0), 2, cv2.LINE_AA)
    for px, py in points:
        cv2.circle(frame, (px, py), 3, (0, 200, 255), -1, cv2.LINE_AA)


def main() -> None:
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(
            "Kamera acilamadi. Baska bir uygulama kamerayi kullaniyor olabilir."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    # MediaPipe 0.10.30+ icin tasks API; eski surumlerde solutions.hands
    hands = create_hands_detector(
        max_num_hands=MAX_HANDS,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    hand_connections = hands.hand_connections

    stabilizer = FingerStabilizer()
    effect_state = EffectState()
    prev_time = time.time()
    fps = 0.0

    print("Program basladi. Cikmak icin 'q' tusuna basin.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Kare okunamadi, cikiliyor.")
                break

            frame = cv2.flip(frame, 1)
            display = frame.copy()
            raw_count = 0

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = hands.process(rgb)

            if result.multi_hand_landmarks and result.multi_handedness:
                hand_landmarks = result.multi_hand_landmarks[0]
                handedness = result.multi_handedness[0].classification[0].label
                raw_count = count_fingers(hand_landmarks, handedness)
                draw_hand_skeleton(display, hand_landmarks, hand_connections)

            stable_count = stabilizer.update(raw_count)
            apply_effect(display, stable_count, effect_state)

            now = time.time()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            draw_hud(display, stable_count, fps)
            cv2.imshow("Parmak Efektleri", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

"""
MediaPipe hand detection — compatible with both old (solutions) and new (tasks) APIs.

In mediapipe >= 0.10.30 versions, mp.solutions was removed.
This module first tries solutions.hands; if unavailable, it falls back to HandLandmarker.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mediapipe as mp
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"


# Eski API ile uyumlu sonuç yapıları
@dataclass
class LandmarkPoint:
    x: float
    y: float
    z: float = 0.0


class NormalizedLandmarkList:
    def __init__(self, landmark: list[LandmarkPoint]) -> None:
        self.landmark = landmark


class ClassificationEntry:
    def __init__(self, label: str) -> None:
        self.label = label


class HandednessEntry:
    def __init__(self, label: str) -> None:
        self.classification = [ClassificationEntry(label)]


class HandProcessResult:
    def __init__(
        self,
        multi_hand_landmarks: list[NormalizedLandmarkList] | None,
        multi_handedness: list[HandednessEntry] | None,
    ) -> None:
        self.multi_hand_landmarks = multi_hand_landmarks
        self.multi_handedness = multi_handedness


def _has_solutions_api() -> bool:
    return hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")


def _normalize_handedness_label(raw: str) -> str:
    """Tasks API 'Left'/'Right' döner; eski API ile aynı formatta tutulur."""
    if raw.lower().startswith("right"):
        return "Right"
    if raw.lower().startswith("left"):
        return "Left"
    return raw


class LegacyHandsDetector:
    """mp.solutions.hands — MediaPipe 0.10.9 ve öncesi."""

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.7,
    ) -> None:
        self.mp_hands = mp.solutions.hands
        self.hand_connections = self.mp_hands.HAND_CONNECTIONS
        self._hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.backend = "solutions"

    def process(self, rgb_frame: np.ndarray) -> HandProcessResult:
        result = self._hands.process(rgb_frame)
        return HandProcessResult(
            multi_hand_landmarks=result.multi_hand_landmarks,
            multi_handedness=result.multi_handedness,
        )

    def close(self) -> None:
        self._hands.close()


class TasksHandsDetector:
    """HandLandmarker — MediaPipe 0.10.30+ (Python 3.14 dahil)."""

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.7,
    ) -> None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Model dosyasi bulunamadi: {MODEL_PATH}\n"
                "Indirmek icin:\n"
                "curl -o models/hand_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            )

        from mediapipe.tasks.python.core import base_options as base_options_lib
        from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
        from mediapipe.tasks.python.vision import HandLandmarksConnections
        from mediapipe.tasks.python.vision.core import image as mp_image
        from mediapipe.tasks.python.vision.core import vision_task_running_mode as running_mode_lib

        self._mp_image = mp_image
        self._timestamp_ms = 0
        self.backend = "tasks"

        self.hand_connections = [
            (conn.start, conn.end)
            for conn in HandLandmarksConnections.HAND_CONNECTIONS
        ]

        options = HandLandmarkerOptions(
            base_options=base_options_lib.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=running_mode_lib.VisionTaskRunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

    def process(self, rgb_frame: np.ndarray) -> HandProcessResult:
        from mediapipe.tasks.python.vision.core import image as mp_image

        if not rgb_frame.flags["C_CONTIGUOUS"]:
            rgb_frame = np.ascontiguousarray(rgb_frame)

        mp_img = mp_image.Image(
            image_format=mp_image.ImageFormat.SRGB,
            data=rgb_frame,
        )
        self._timestamp_ms += 33
        result = self._landmarker.detect_for_video(mp_img, self._timestamp_ms)

        if not result.hand_landmarks:
            return HandProcessResult(None, None)

        landmarks_list = []
        handedness_list = []

        for i, hand_lms in enumerate(result.hand_landmarks):
            points = [
                LandmarkPoint(x=lm.x, y=lm.y, z=lm.z)
                for lm in hand_lms
            ]
            landmarks_list.append(NormalizedLandmarkList(points))

            label = "Right"
            if result.handedness and i < len(result.handedness):
                cats = result.handedness[i]
                if cats and cats[0].category_name:
                    label = _normalize_handedness_label(cats[0].category_name)
            handedness_list.append(HandednessEntry(label))

        return HandProcessResult(landmarks_list, handedness_list)

    def close(self) -> None:
        self._landmarker.close()


def create_hands_detector(
    max_num_hands: int = 1,
    min_detection_confidence: float = 0.7,
    min_tracking_confidence: float = 0.7,
) -> LegacyHandsDetector | TasksHandsDetector:
    """
    El algılayıcı oluşturur.

    Önce mp.solutions.hands dener (eski MediaPipe).
    Yoksa HandLandmarker tasks API kullanır (yeni MediaPipe).
    """
    if _has_solutions_api():
        print("[MediaPipe] solutions.hands API kullaniliyor.")
        return LegacyHandsDetector(
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    print(
        "[MediaPipe] solutions API bu surumde yok; "
        "HandLandmarker (tasks) kullaniliyor."
    )
    return TasksHandsDetector(
        max_num_hands=max_num_hands,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )

# Copyright (c) 2025
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import onnxruntime as ort
from cached_property import cached_property

from src.constants import ENV
from src.services.dto.bounding_box import BoundingBoxDTO
from src.services.facescan.imgscaler.imgscaler import ImgScaler
from src.services.facescan.plugins import base, mixins, exceptions
from src.services.imgtools.types import Array3D

logger = logging.getLogger(__name__)


ALIGN_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def _align_face(img: Array3D, landmarks: np.ndarray, out_size: int) -> Array3D:
    """Align face to a canonical 5-point template using similarity transform."""
    if landmarks.shape != (5, 2):
        return cv2.resize(img, (out_size, out_size))
    src = landmarks.astype(np.float32)
    dst = ALIGN_TEMPLATE * (out_size / 112.0)
    transform, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if transform is None:
        return cv2.resize(img, (out_size, out_size))
    return cv2.warpAffine(img, transform, (out_size, out_size), borderValue=0)


class AuraFaceMixin:
    _ctx_id = ENV.GPU_IDX

    @staticmethod
    def _resolve_model_path(env_var: str, default_path: Path, filename: str) -> Path:
        override = os.getenv(env_var)
        if override:
            path = Path(override).expanduser()
            if path.exists():
                return path
            raise exceptions.ModelImportException(
                f"Model path from {env_var} does not exist: {path}"
            )
        candidate = default_path / filename
        if candidate.exists():
            return candidate
        raise exceptions.ModelImportException(
            f"Model file not found: {candidate}. Place the ONNX model there or set {env_var}."
        )

    @staticmethod
    def _resolve_optional_model_path(env_var: str, default_path: Path, filename: str) -> Optional[Path]:
        """Resolve optional model path; return None when the file is missing."""
        try:
            return AuraFaceMixin._resolve_model_path(env_var, default_path, filename)
        except exceptions.ModelImportException as exc:  # pragma: no cover - optional load path
            logger.info("AuraFace optional model skipped: %s", exc)
            return None


class FaceDetector(AuraFaceMixin, mixins.FaceDetectorMixin, base.BasePlugin):
    ml_models = (
        ('yunet_2023mar', ''),
    )
    IMAGE_SIZE = 112
    IMG_LENGTH_LIMIT = ENV.IMG_LENGTH_LIMIT
    SCORE_THRESHOLD = 0.8
    NMS_THRESHOLD = 0.3
    TOP_K = 5000
    INPUT_SIZE = (320, 320)

    def __init__(self, ml_model_name: str = None):
        self.ml_model_name = ml_model_name
        self.det_prob_threshold = self.SCORE_THRESHOLD

    @cached_property
    def _detector(self):
        model_file = self._resolve_model_path(
            'AURAFACE_DET_MODEL_PATH',
            self.ml_model.path,
            'face_detection_yunet_2023mar.onnx',
        )
        logger.info("Loading Yunet model from %s", model_file)
        detector = cv2.FaceDetectorYN.create(
            model=str(model_file),
            config='',
            input_size=self.INPUT_SIZE,
            score_threshold=self.SCORE_THRESHOLD,
            nms_threshold=self.NMS_THRESHOLD,
            top_k=self.TOP_K,
        )
        try:
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                detector.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                detector.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        except Exception as exc:  # pragma: no cover - fallback path
            logger.warning("CUDA backend not available for Yunet: %s", exc)
        return detector

    def find_faces(self, img: Array3D, det_prob_threshold: float = None) -> List[BoundingBoxDTO]:
        if det_prob_threshold is None:
            det_prob_threshold = self.det_prob_threshold
        assert 0 <= det_prob_threshold <= 1

        scaler = ImgScaler(self.IMG_LENGTH_LIMIT)
        downscaled = scaler.downscale_img(img)
        detector = self._detector
        detector.setInputSize((downscaled.shape[1], downscaled.shape[0]))
        _, detections = detector.detect(downscaled)
        if detections is None:
            return []

        boxes: List[BoundingBoxDTO] = []
        for det in detections:
            x, y, w, h, score = det[:5]
            score = float(score)
            if score < det_prob_threshold:
                continue
            # Clamp to valid probability range to satisfy BoundingBoxDTO validation
            score = max(0.0, min(score, 1.0))
            landmarks = det[5:].reshape((5, 2))
            downscaled_box = BoundingBoxDTO(
                x_min=int(x),
                y_min=int(y),
                x_max=int(x + w),
                y_max=int(y + h),
                probability=score,
                np_landmarks=landmarks.astype(np.float32),
            )
            box = downscaled_box.scaled(scaler.upscale_coefficient)
            boxes.append(box)
        return boxes

    def crop_face(self, img: Array3D, box: BoundingBoxDTO) -> Array3D:
        if box._np_landmarks is None:
            x_min = max(box.x_min, 0)
            y_min = max(box.y_min, 0)
            x_max = min(box.x_max, img.shape[1])
            y_max = min(box.y_max, img.shape[0])
            return cv2.resize(img[y_min:y_max, x_min:x_max], (self.IMAGE_SIZE, self.IMAGE_SIZE))
        return _align_face(img, box._np_landmarks, self.IMAGE_SIZE)


class Calculator(AuraFaceMixin, mixins.CalculatorMixin, base.BasePlugin):
    ml_models = (
        # Tuned for new distances (p99 ~0.24): map 0.24 -> ~0.95 similarity
        ('auraface_onnx', '', (0.36, 12.0), 0.25),
    )
    METRIC_FILENAME = 'custom_face_model_metric.onnx'
    METRIC_ENV_VAR = 'AURAFACE_METRIC_MODEL_PATH'
    INPUT_SIZE = 112

    @cached_property
    def _session(self):
        model_file = self._resolve_model_path(
            'AURAFACE_EMB_MODEL_PATH',
            self.ml_model.path,
            'auraface.onnx',
        )
        logger.info("Loading AuraFace embedding model from %s", model_file)
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        return ort.InferenceSession(str(model_file), providers=providers)

    @property
    def _input_name(self):
        return self._session.get_inputs()[0].name

    @cached_property
    def _metric_session(self) -> Optional[ort.InferenceSession]:
        metric_file = self._resolve_optional_model_path(
            self.METRIC_ENV_VAR,
            self.ml_model.path,
            self.METRIC_FILENAME,
        )
        if metric_file is None:
            return None
        logger.info("Loading AuraFace metric brain from %s", metric_file)
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        return ort.InferenceSession(str(metric_file), providers=providers)

    @property
    def _metric_input_name(self) -> Optional[str]:
        if self._metric_session is None:
            return None
        return self._metric_session.get_inputs()[0].name

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vec)
        if norm > 0:
            return vec / norm
        return vec

    def _apply_brain(self, embedding: np.ndarray) -> np.ndarray:
        """Pass embedding through optional metric brain network."""
        session = self._metric_session
        input_name = self._metric_input_name
        if session is None or not input_name:
            return embedding

        input_tensor = embedding.astype(np.float32)
        if input_tensor.ndim == 1:
            input_tensor = input_tensor[np.newaxis, :]

        outputs = session.run(None, {input_name: input_tensor})
        refined = outputs[0]
        if refined.ndim > 1:
            refined = refined.reshape(refined.shape[0], -1)[0]
        else:
            refined = refined.flatten()
        return self._normalize(refined)

    def calc_embedding(self, face_img: Array3D) -> Array3D:
        img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.INPUT_SIZE, self.INPUT_SIZE))
        img = img.astype(np.float32)
        img = (img - 127.5) / 128.0
        img = np.transpose(img, (2, 0, 1))[np.newaxis, :]
        outputs = self._session.run(None, {self._input_name: img})
        embedding = outputs[0].reshape(-1)
        embedding = self._normalize(embedding)
        return self._apply_brain(embedding)

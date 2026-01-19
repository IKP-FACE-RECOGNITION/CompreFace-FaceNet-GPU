# Copyright (c) 2025
#
# Apache 2.0

import logging
from pathlib import Path
from typing import List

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


class SCRFDFaceDetector(mixins.FaceDetectorMixin, base.BasePlugin):
    """SCRFD detector using ONNX Runtime. Expects an ONNX with outputs: boxes (1,N,4), scores (1,N,1), kps (1,N,10)."""

    ml_models = (
        ('scrfd_10g_bnkps', ''),
    )
    IMAGE_SIZE = 112
    IMG_LENGTH_LIMIT = ENV.IMG_LENGTH_LIMIT
    INPUT_SIZE = 640  # expected square input for common SCRFD ONNX exports
    SCORE_THRESHOLD = 0.5
    NMS_THRESHOLD = 0.4

    def __init__(self, ml_model_name: str = None):
        self.ml_model_name = ml_model_name
        self.det_prob_threshold = self.SCORE_THRESHOLD

    @cached_property
    def _session(self):
        model_file = self._resolve_model_path(
            'AURAFACE_SCRFD_MODEL_PATH',
            self.ml_model.path,
            'scrfd_10g_bnkps.onnx',
        )
        logger.info("Loading SCRFD model from %s", model_file)
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        return ort.InferenceSession(str(model_file), providers=providers)

    @cached_property
    def _input_name(self):
        return self._session.get_inputs()[0].name

    def _resolve_model_path(self, env_var: str, default_path: Path, filename: str) -> Path:
        override = Path(str(ENV.__dict__.get(env_var, '') or ''))
        if override and str(override) != '.' and override.exists():
            return override
        candidate = default_path / filename
        if candidate.exists():
            return candidate
        raise exceptions.ModelImportException(
            f"Model file not found: {candidate}. Place the ONNX model there or set {env_var}."
        )

    def find_faces(self, img: Array3D, det_prob_threshold: float = None) -> List[BoundingBoxDTO]:
        if det_prob_threshold is None:
            det_prob_threshold = self.det_prob_threshold
        assert 0 <= det_prob_threshold <= 1

        scaler = ImgScaler(self.IMG_LENGTH_LIMIT)
        downscaled = scaler.downscale_img(img)
        h, w, _ = downscaled.shape
        scale_x = w / self.INPUT_SIZE
        scale_y = h / self.INPUT_SIZE

        resized = cv2.resize(downscaled, (self.INPUT_SIZE, self.INPUT_SIZE))
        blob = resized.astype(np.float32)
        blob = np.transpose(blob, (2, 0, 1))  # CHW
        blob = np.expand_dims(blob, 0)

        outputs = self._session.run(None, {self._input_name: blob})
        # Expect boxes: (1,N,4), scores: (1,N,1), kps: (1,N,10)
        if len(outputs) < 3:
            raise exceptions.ModelImportException("SCRFD model outputs unexpected shape/count")

        boxes_raw = outputs[0].squeeze(0)
        scores_raw = outputs[1].squeeze(0).reshape(-1)
        kps_raw = outputs[2].squeeze(0)

        boxes: List[BoundingBoxDTO] = []
        for i in range(scores_raw.shape[0]):
            score = float(scores_raw[i])
            if score < det_prob_threshold:
                continue
            x1, y1, x2, y2 = boxes_raw[i]
            lm = kps_raw[i].reshape(5, 2)
            # scale back to original image
            x_min = int(x1 * scale_x)
            y_min = int(y1 * scale_y)
            x_max = int(x2 * scale_x)
            y_max = int(y2 * scale_y)
            landmarks = lm.copy()
            landmarks[:, 0] *= scale_x
            landmarks[:, 1] *= scale_y
            box = BoundingBoxDTO(
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                probability=score,
                np_landmarks=landmarks.astype(np.float32),
            )
            boxes.append(box)

        # Simple NMS (optional). Skip if few boxes
        boxes = self._nms(boxes, self.NMS_THRESHOLD)
        return boxes

    def _nms(self, boxes: List[BoundingBoxDTO], iou_thresh: float) -> List[BoundingBoxDTO]:
        if len(boxes) <= 1:
            return boxes
        boxes_sorted = sorted(boxes, key=lambda b: b.probability, reverse=True)
        kept = []
        while boxes_sorted:
            current = boxes_sorted.pop(0)
            kept.append(current)
            boxes_sorted = [b for b in boxes_sorted if self._iou(current, b) < iou_thresh]
        return kept

    @staticmethod
    def _iou(a: BoundingBoxDTO, b: BoundingBoxDTO) -> float:
        x1 = max(a.x_min, b.x_min)
        y1 = max(a.y_min, b.y_min)
        x2 = min(a.x_max, b.x_max)
        y2 = min(a.y_max, b.y_max)
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        if inter == 0:
            return 0.0
        area_a = (a.x_max - a.x_min) * (a.y_max - a.y_min)
        area_b = (b.x_max - b.x_min) * (b.y_max - b.y_min)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def crop_face(self, img: Array3D, box: BoundingBoxDTO) -> Array3D:
        # Reuse AuraFace alignment if landmarks available
        from .auraface import _align_face  # avoid circular import at module load
        if box._np_landmarks is None:
            x_min = max(box.x_min, 0)
            y_min = max(box.y_min, 0)
            x_max = min(box.x_max, img.shape[1])
            y_max = min(box.y_max, img.shape[0])
            return cv2.resize(img[y_min:y_max, x_min:x_max], (self.IMAGE_SIZE, self.IMAGE_SIZE))
        return _align_face(img, box._np_landmarks, self.IMAGE_SIZE)

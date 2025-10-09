# #  Copyright (c) 2020 the original author or authors
# #
# #  Licensed under the Apache License, Version 2.0 (the "License");
# #  you may not use this file except in compliance with the License.
# #  You may obtain a copy of the License at
# #
# #       https://www.apache.org/licenses/LICENSE-2.0
# #
# #  Unless required by applicable law or agreed to in writing, software
# #  distributed under the License is distributed on an "AS IS" BASIS,
# #  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# #  or implied. See the License for the specific language governing
# #  permissions and limitations under the License.

# import logging
# import math 
# from collections import namedtuple 
# from typing import List

# import numpy as np 
# import tensorflow.compat.v1 as tf1 
# from tensorflow.python.platform import gfile 
# from cached_property import cached_property

# # import sys 
# # sys.path.append('srcext') 
# # from mtcnn import MTCNN
# from mtcnn import MTCNN

# from src.constants import ENV
# from src.services.dto.bounding_box import BoundingBoxDTO
# from src.services.facescan.plugins import mixins
# from src.services.facescan.imgscaler.imgscaler import ImgScaler
# from src.services.imgtools.proc_img import crop_img, squish_img
# from src.services.imgtools.types import Array3D
# from src.services.utils.pyutils import get_current_dir  

# from src.services.facescan.plugins import base
# from src._endpoints import FaceDetection

# CURRENT_DIR = get_current_dir(__file__)
# logger = logging.getLogger(__name__)
# _EmbeddingCalculator = namedtuple('_EmbeddingCalculator', 'graph sess')
# _FaceDetectionNets = namedtuple('_FaceDetectionNets', 'pnet rnet onet')

# def prewhiten(img):
#     """ Normalize image."""
#     mean = np.mean(img)
#     std = np.std(img)
#     std_adj = np.maximum(std, 1.0 / np.sqrt(img.size))
#     y = np.multiply(np.subtract(img, mean), 1 / std_adj)
#     return y    

# class FaceDetector(mixins.FaceDetectorMixin, base.BasePlugin):
#     FACE_MIN_SIZE = 20
#     SCALE_FACTOR = 0.709
#     IMAGE_SIZE = 160
#     IMG_LENGTH_LIMIT = ENV.IMG_LENGTH_LIMIT
#     KEYPOINTS_ORDER = ['left_eye', 'right_eye', 'nose', 'mouth_left', 'mouth_right']

#     # detection settings
#     det_prob_threshold = 0.85
#     det_threshold_a = 0.9436513301
#     det_threshold_b = 0.7059968943
#     det_threshold_c = 0.5506904359

#     # face alignment settings (were calculated for current detector)
#     left_margin = 0.2125984251968504
#     right_margin = 0.2230769230769231
#     top_margin = 0.10526315789473684
#     bottom_margin = 0.09868421052631579

#     @cached_property
#     def _face_detection_net(self):
#         device = "GPU:0" if tf1.test.is_gpu_available() else "CPU:0"
#         # return MTCNN(
#         #     min_face_size=self.FACE_MIN_SIZE,
#         #     scale_factor=self.SCALE_FACTOR,
#         #     steps_threshold=[self.det_threshold_a, self.det_threshold_b, self.det_threshold_c],
#         #     device="GPU:0"
#         # )
#         return MTCNN(device=device)

#     def crop_face(self, img: Array3D, box: BoundingBoxDTO) -> Array3D:
#         return squish_img(crop_img(img, box), (self.IMAGE_SIZE, self.IMAGE_SIZE))    

#     def find_faces(self, img: Array3D, det_prob_threshold: float = None) -> List[BoundingBoxDTO]:
#         if det_prob_threshold is None:
#             det_prob_threshold = self.det_prob_threshold
#         assert 0 <= det_prob_threshold <= 1
#         scaler = ImgScaler(self.IMG_LENGTH_LIMIT)
#         img = scaler.downscale_img(img)

#         if FaceDetection.SKIPPING_FACE_DETECTION:
#             bounding_boxes = []
#             bounding_boxes.append({
#                 'box': [0, 0, img.shape[0], img.shape[1]],
#                 'confidence': 1.0,
#                 'keypoints': {
#                     'left_eye': (),
#                     'right_eye': (),
#                     'nose': (),
#                     'mouth_left': (),
#                     'mouth_right': (),
#                 }
#             })
#             det_prob_threshold = self.det_prob_threshold
#             detect_face_result = bounding_boxes
#         else:
#             fdn = self._face_detection_net
#             detect_face_result = fdn.detect_faces(img)
#             logger.debug(f"FaceDetector.find_faces: detect_face_result = {detect_face_result}")         
            
#         img_size = np.asarray(img.shape)[0:2]
#         bounding_boxes = []
        
#         for face in detect_face_result:
#             x, y, w, h = face["box"]
#             box = BoundingBoxDTO(
#                 x_min=int(np.maximum(x - (self.left_margin * w), 0)),
#                 y_min=int(np.maximum(y - (self.top_margin * h), 0)),
#                 x_max=int(np.minimum(x + w + (self.right_margin * w), img_size[1])),
#                 y_max=int(np.minimum(y + h + (self.bottom_margin * h), img_size[0])),
#                 np_landmarks=np.array([list(face['keypoints'][point_name]) for point_name in self.KEYPOINTS_ORDER]),
#                 probability=face['confidence']
#             )
#             logger.debug(f"Found: {box}")
#             bounding_boxes.append(box)
            
#         filtered_bounding_boxes = []
#         for box in bounding_boxes:
#             box = box.scaled(scaler.upscale_coefficient)
#             if box.probability <= det_prob_threshold:
#                 logger.debug(f'Box filtered out because below threshold ({det_prob_threshold}): {box}')
#                 continue
#             filtered_bounding_boxes.append(box)
#         return filtered_bounding_boxes  
    
# class Calculator(mixins.CalculatorMixin, base.BasePlugin):
#     ml_models = (
#         # VGGFace2 training set, 0.9965 LFW accuracy
#         ('20180402-114759', '1im5Qq006ZEV_tViKh3cgia_Q4jJ13bRK', (1.1817961, 5.291995557), 0.4),
#         # CASIA-WebFace training set, 0.9905 LFW accuracy
#         ('20180408-102900', '100w4JIUz44Tkwte9F-wEH0DOFsY-bPaw', (1.1362496, 5.803152427), 0.4),
#         # CASIA-WebFace-Masked, 0.9873 LFW, 0.9667 LFW-Masked (orig model has 0.9350 on LFW-Masked)
#         ('inception_resnetv1_casia_masked', '1FddVjS3JbtUOjgO0kWs43CAh0nJH2RrG', (1.1145709, 4.554903071), 0.6)
#     )
#     BATCH_SIZE = 25

#     @property
#     def ml_model_file(self):
#         return str(self.ml_model.path / f'{self.ml_model.name}.pb')

#     def calc_embedding(self, face_img: Array3D) -> Array3D:
#         return self._calculate_embeddings([face_img])[0]

#     @cached_property
#     def _embedding_calculator(self):
#         with tf1.Graph().as_default() as graph:
#             graph_def = tf1.GraphDef()
#             with gfile.FastGFile(self.ml_model_file, 'rb') as f:
#                 model = f.read()
#             graph_def.ParseFromString(model)
#             tf1.import_graph_def(graph_def, name='')
#             return _EmbeddingCalculator(graph=graph, sess=tf1.Session(graph=graph))

#     def _calculate_embeddings(self, cropped_images):
#         """Run forward pass to calculate embeddings"""
#         prewhitened_images = [prewhiten(img) for img in cropped_images]
#         calc_model = self._embedding_calculator
#         graph_images_placeholder = calc_model.graph.get_tensor_by_name("input:0")
#         graph_embeddings = calc_model.graph.get_tensor_by_name("embeddings:0")
#         graph_phase_train_placeholder = calc_model.graph.get_tensor_by_name("phase_train:0")
#         embedding_size = graph_embeddings.get_shape()[1]
#         image_count = len(prewhitened_images)
#         batches_per_epoch = int(math.ceil(1.0 * image_count / self.BATCH_SIZE))
#         embeddings = np.zeros((image_count, embedding_size))
#         for i in range(batches_per_epoch):  
#             start_index = i * self.BATCH_SIZE
#             end_index = min((i + 1) * self.BATCH_SIZE, image_count)
#             feed_dict = {graph_images_placeholder: prewhitened_images, graph_phase_train_placeholder: False}
#             embeddings[start_index:end_index, :] = calc_model.sess.run(
#                 graph_embeddings, feed_dict=feed_dict)
#         return embeddings

# class LandmarksDetector(mixins.LandmarksDetectorMixin, base.BasePlugin):
#     """ Extract landmarks from FaceDetector results.""" 
# class PoseEstimator(mixins.PoseEstimatorMixin, base.BasePlugin):
#     """ Estimate head rotation regarding the camera """
    
#     @staticmethod
#     def landmarks_names_ordered():
#         """ List of lanmarks names orderred as in detector """
#         return FaceDetector.KEYPOINTS_ORDER

# =============================================================================================================================================

# FROM 0.56 TO 0.59

# > Uses all facial landmarks (both eyes, nose, both mouth corners) for precise alignment.
# This handles rotation, scale, and translation much better than just eye alignment.

# > Applies Contrast Limited Adaptive Histogram Equalization to the L channel in LAB color space.
# This dramatically improves comparison across different lighting conditions.

# > Logs blur scores so you can identify low-quality images that might hurt accuracy.


# import logging
# import math 
# from collections import namedtuple 
# from typing import List, Tuple

# import numpy as np 
# import tensorflow.compat.v1 as tf1 
# from tensorflow.python.platform import gfile 
# from cached_property import cached_property
# import cv2

# # import sys 
# # sys.path.append('srcext') 
# # from mtcnn import MTCNN
# from mtcnn import MTCNN

# from src.constants import ENV
# from src.services.dto.bounding_box import BoundingBoxDTO
# from src.services.facescan.plugins import mixins
# from src.services.facescan.imgscaler.imgscaler import ImgScaler
# from src.services.imgtools.proc_img import crop_img, squish_img
# from src.services.imgtools.types import Array3D
# from src.services.utils.pyutils import get_current_dir  

# from src.services.facescan.plugins import base
# from src._endpoints import FaceDetection

# CURRENT_DIR = get_current_dir(__file__)
# logger = logging.getLogger(__name__)
# _EmbeddingCalculator = namedtuple('_EmbeddingCalculator', 'graph sess')
# _FaceDetectionNets = namedtuple('_FaceDetectionNets', 'pnet rnet onet')

# def prewhiten(img):
#     """ Normalize image."""
#     mean = np.mean(img)
#     std = np.std(img)
#     std_adj = np.maximum(std, 1.0 / np.sqrt(img.size))
#     y = np.multiply(np.subtract(img, mean), 1 / std_adj)
#     return y    

# class FaceDetector(mixins.FaceDetectorMixin, base.BasePlugin):
#     FACE_MIN_SIZE = 20
#     SCALE_FACTOR = 0.709
#     IMAGE_SIZE = 160
#     IMG_LENGTH_LIMIT = ENV.IMG_LENGTH_LIMIT
#     KEYPOINTS_ORDER = ['left_eye', 'right_eye', 'nose', 'mouth_left', 'mouth_right']

#     # detection settings
#     det_prob_threshold = 0.85
#     det_threshold_a = 0.9436513301
#     det_threshold_b = 0.7059968943
#     det_threshold_c = 0.5506904359

#     # face alignment settings (were calculated for current detector)
#     left_margin = 0.2125984251968504
#     right_margin = 0.2230769230769231
#     top_margin = 0.10526315789473684
#     bottom_margin = 0.09868421052631579

#     # Standard landmark positions for 160x160 aligned face
#     REFERENCE_LANDMARKS = np.array([
#         [45.0, 52.0],   # left_eye
#         [115.0, 52.0],  # right_eye
#         [80.0, 85.0],   # nose
#         [52.0, 115.0],  # mouth_left
#         [108.0, 115.0]  # mouth_right
#     ], dtype=np.float32)

#     @cached_property
#     def _face_detection_net(self):
#         device = "GPU:0" if tf1.test.is_gpu_available() else "CPU:0"
#         # return MTCNN(
#         #     min_face_size=self.FACE_MIN_SIZE,
#         #     scale_factor=self.SCALE_FACTOR,
#         #     steps_threshold=[self.det_threshold_a, self.det_threshold_b, self.det_threshold_c],
#         #     device="GPU:0"
#         # )
#         return MTCNN(device=device)

#     def _estimate_blur(self, img: Array3D) -> float:
#         """Estimate blur using Laplacian variance. Higher = sharper."""
#         gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if len(img.shape) == 3 else img
#         laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
#         return laplacian_var

#     def _normalize_lighting(self, img: Array3D) -> Array3D:
#         """Normalize lighting using CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
#         # Convert to LAB color space
#         lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
#         l, a, b = cv2.split(lab)
        
#         # Apply CLAHE to L channel
#         clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
#         l_clahe = clahe.apply(l)
        
#         # Merge channels and convert back to RGB
#         lab_clahe = cv2.merge([l_clahe, a, b])
#         normalized = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)
        
#         return normalized

#     def _align_face_with_similarity_transform(self, img: Array3D, landmarks: np.ndarray) -> Tuple[Array3D, bool]:
#         """
#         Align face using similarity transformation (rotation, scale, translation) based on all 5 landmarks.
#         Returns aligned image and success flag.
#         """
#         if landmarks is None or len(landmarks) != 5:
#             logger.warning("Invalid landmarks for alignment")
#             return img, False
        
#         # Ensure landmarks are float32
#         src_landmarks = landmarks.astype(np.float32)
        
#         # Calculate similarity transform matrix
#         transform_matrix = cv2.estimateAffinePartial2D(
#             src_landmarks, 
#             self.REFERENCE_LANDMARKS,
#             method=cv2.LMEDS
#         )[0]
        
#         if transform_matrix is None:
#             logger.warning("Could not compute transformation matrix")
#             return img, False
        
#         # Apply transformation
#         aligned = cv2.warpAffine(
#             img, 
#             transform_matrix, 
#             (self.IMAGE_SIZE, self.IMAGE_SIZE),
#             flags=cv2.INTER_LINEAR,
#             borderMode=cv2.BORDER_CONSTANT,
#             borderValue=(0, 0, 0)
#         )
        
#         logger.debug("Face aligned using 5-point similarity transformation")
#         return aligned, True

#     def crop_face(self, img: Array3D, box: BoundingBoxDTO) -> Array3D:
#         # First crop the face
#         cropped = crop_img(img, box)
        
#         # Check blur quality
#         blur_score = self._estimate_blur(cropped)
#         logger.debug(f"Face blur score: {blur_score:.2f} (higher is sharper)")
        
#         # Normalize lighting for better comparison
#         normalized = self._normalize_lighting(cropped)
        
#         # Check if landmarks are available for alignment
#         if hasattr(box, 'np_landmarks') and box.np_landmarks is not None and len(box.np_landmarks) == 5:
#             # Adjust landmark coordinates to be relative to the cropped image
#             adjusted_landmarks = box.np_landmarks.copy()
#             adjusted_landmarks[:, 0] -= box.x_min  # Adjust x coordinates
#             adjusted_landmarks[:, 1] -= box.y_min  # Adjust y coordinates
            
#             # Scale landmarks to match the normalized image size if needed
#             scale_x = normalized.shape[1] / cropped.shape[1]
#             scale_y = normalized.shape[0] / cropped.shape[0]
#             adjusted_landmarks[:, 0] *= scale_x
#             adjusted_landmarks[:, 1] *= scale_y
            
#             # Align using all 5 landmarks with similarity transform
#             aligned, success = self._align_face_with_similarity_transform(normalized, adjusted_landmarks)
            
#             if not success:
#                 logger.warning("Alignment failed, using resize only")
#                 aligned = squish_img(normalized, (self.IMAGE_SIZE, self.IMAGE_SIZE))
#         else:
#             logger.warning("No landmarks available for 5-point alignment, using resize only")
#             aligned = squish_img(normalized, (self.IMAGE_SIZE, self.IMAGE_SIZE))
        
#         return aligned

#     def find_faces(self, img: Array3D, det_prob_threshold: float = None) -> List[BoundingBoxDTO]:
#         if det_prob_threshold is None:
#             det_prob_threshold = self.det_prob_threshold
#         assert 0 <= det_prob_threshold <= 1
#         scaler = ImgScaler(self.IMG_LENGTH_LIMIT)
#         img = scaler.downscale_img(img)

#         if FaceDetection.SKIPPING_FACE_DETECTION:
#             bounding_boxes = []
#             bounding_boxes.append({
#                 'box': [0, 0, img.shape[0], img.shape[1]],
#                 'confidence': 1.0,
#                 'keypoints': {
#                     'left_eye': (),
#                     'right_eye': (),
#                     'nose': (),
#                     'mouth_left': (),
#                     'mouth_right': (),
#                 }
#             })
#             det_prob_threshold = self.det_prob_threshold
#             detect_face_result = bounding_boxes
#         else:
#             fdn = self._face_detection_net
#             detect_face_result = fdn.detect_faces(img)
#             logger.debug(f"FaceDetector.find_faces: detect_face_result = {detect_face_result}")         
            
#         img_size = np.asarray(img.shape)[0:2]
#         bounding_boxes = []
        
#         for face in detect_face_result:
#             x, y, w, h = face["box"]
#             box = BoundingBoxDTO(
#                 x_min=int(np.maximum(x - (self.left_margin * w), 0)),
#                 y_min=int(np.maximum(y - (self.top_margin * h), 0)),
#                 x_max=int(np.minimum(x + w + (self.right_margin * w), img_size[1])),
#                 y_max=int(np.minimum(y + h + (self.bottom_margin * h), img_size[0])),
#                 np_landmarks=np.array([list(face['keypoints'][point_name]) for point_name in self.KEYPOINTS_ORDER]),
#                 probability=face['confidence']
#             )
#             logger.debug(f"Found: {box}")
#             bounding_boxes.append(box)
            
#         filtered_bounding_boxes = []
#         for box in bounding_boxes:
#             box = box.scaled(scaler.upscale_coefficient)
#             if box.probability <= det_prob_threshold:
#                 logger.debug(f'Box filtered out because below threshold ({det_prob_threshold}): {box}')
#                 continue
#             filtered_bounding_boxes.append(box)
#         return filtered_bounding_boxes  
    
# class Calculator(mixins.CalculatorMixin, base.BasePlugin):
#     ml_models = (
#         # VGGFace2 training set, 0.9965 LFW accuracy
#         ('20180402-114759', '1im5Qq006ZEV_tViKh3cgia_Q4jJ13bRK', (1.1817961, 5.291995557), 0.4),
#         # CASIA-WebFace training set, 0.9905 LFW accuracy
#         ('20180408-102900', '100w4JIUz44Tkwte9F-wEH0DOFsY-bPaw', (1.1362496, 5.803152427), 0.4),
#         # CASIA-WebFace-Masked, 0.9873 LFW, 0.9667 LFW-Masked (orig model has 0.9350 on LFW-Masked)
#         ('inception_resnetv1_casia_masked', '1FddVjS3JbtUOjgO0kWs43CAh0nJH2RrG', (1.1145709, 4.554903071), 0.6)
#     )
#     BATCH_SIZE = 25

#     @property
#     def ml_model_file(self):
#         return str(self.ml_model.path / f'{self.ml_model.name}.pb')

#     def calc_embedding(self, face_img: Array3D) -> Array3D:
#         return self._calculate_embeddings([face_img])[0]

#     @cached_property
#     def _embedding_calculator(self):
#         with tf1.Graph().as_default() as graph:
#             graph_def = tf1.GraphDef()
#             with gfile.FastGFile(self.ml_model_file, 'rb') as f:
#                 model = f.read()
#             graph_def.ParseFromString(model)
#             tf1.import_graph_def(graph_def, name='')
#             return _EmbeddingCalculator(graph=graph, sess=tf1.Session(graph=graph))

#     def _calculate_embeddings(self, cropped_images):
#         """Run forward pass to calculate embeddings"""
#         prewhitened_images = [prewhiten(img) for img in cropped_images]
#         calc_model = self._embedding_calculator
#         graph_images_placeholder = calc_model.graph.get_tensor_by_name("input:0")
#         graph_embeddings = calc_model.graph.get_tensor_by_name("embeddings:0")
#         graph_phase_train_placeholder = calc_model.graph.get_tensor_by_name("phase_train:0")
#         embedding_size = graph_embeddings.get_shape()[1]
#         image_count = len(prewhitened_images)
#         batches_per_epoch = int(math.ceil(1.0 * image_count / self.BATCH_SIZE))
#         embeddings = np.zeros((image_count, embedding_size))
#         for i in range(batches_per_epoch):  
#             start_index = i * self.BATCH_SIZE
#             end_index = min((i + 1) * self.BATCH_SIZE, image_count)
#             feed_dict = {graph_images_placeholder: prewhitened_images, graph_phase_train_placeholder: False}
#             embeddings[start_index:end_index, :] = calc_model.sess.run(
#                 graph_embeddings, feed_dict=feed_dict)
#         return embeddings

# class LandmarksDetector(mixins.LandmarksDetectorMixin, base.BasePlugin):
#     """ Extract landmarks from FaceDetector results.""" 
# class PoseEstimator(mixins.PoseEstimatorMixin, base.BasePlugin):
#     """ Estimate head rotation regarding the camera """
    
#     @staticmethod
#     def landmarks_names_ordered():
#         """ List of lanmarks names orderred as in detector """
#         return FaceDetector.KEYPOINTS_ORDER

# =============================================================================================================================================

# FROM 0.59 TO 0.61

# > Use Face Frontalization - _frontalize_face() detects head angle and warps tilted faces toward frontal view using perspective transformation.

# > Use Aggressive Preprocessing Pipeline:
# + Denoising - Removes noise from low-quality images
# + Gamma Correction - Auto-adjusts brightness for dark/bright images
# + Sharpening - Enhances blurry faces using unsharp masking
# + Enhanced CLAHE - More aggressive lighting normalization (clipLimit 3.0)

import logging
import math 
from collections import namedtuple 
from typing import List, Tuple

import numpy as np 
import tensorflow.compat.v1 as tf1 
from tensorflow.python.platform import gfile 
from cached_property import cached_property
import cv2

# import sys 
# sys.path.append('srcext') 
# from mtcnn import MTCNN
from mtcnn import MTCNN

from src.constants import ENV
from src.services.dto.bounding_box import BoundingBoxDTO
from src.services.facescan.plugins import mixins
from src.services.facescan.imgscaler.imgscaler import ImgScaler
from src.services.imgtools.proc_img import crop_img, squish_img
from src.services.imgtools.types import Array3D
from src.services.utils.pyutils import get_current_dir  

from src.services.facescan.plugins import base
from src._endpoints import FaceDetection

CURRENT_DIR = get_current_dir(__file__)
logger = logging.getLogger(__name__)
_EmbeddingCalculator = namedtuple('_EmbeddingCalculator', 'graph sess')
_FaceDetectionNets = namedtuple('_FaceDetectionNets', 'pnet rnet onet')

def prewhiten(img):
    """ Normalize image."""
    mean = np.mean(img)
    std = np.std(img)
    std_adj = np.maximum(std, 1.0 / np.sqrt(img.size))
    y = np.multiply(np.subtract(img, mean), 1 / std_adj)
    return y    

class FaceDetector(mixins.FaceDetectorMixin, base.BasePlugin):
    FACE_MIN_SIZE = 20
    SCALE_FACTOR = 0.709
    IMAGE_SIZE = 160
    IMG_LENGTH_LIMIT = ENV.IMG_LENGTH_LIMIT
    KEYPOINTS_ORDER = ['left_eye', 'right_eye', 'nose', 'mouth_left', 'mouth_right']

    # detection settings
    det_prob_threshold = 0.85
    det_threshold_a = 0.9436513301
    det_threshold_b = 0.7059968943
    det_threshold_c = 0.5506904359

    # face alignment settings (were calculated for current detector)
    left_margin = 0.2125984251968504
    right_margin = 0.2230769230769231
    top_margin = 0.10526315789473684
    bottom_margin = 0.09868421052631579

    # Standard landmark positions for 160x160 aligned face
    REFERENCE_LANDMARKS = np.array([
        [45.0, 52.0],   # left_eye
        [115.0, 52.0],  # right_eye
        [80.0, 85.0],   # nose
        [52.0, 115.0],  # mouth_left
        [108.0, 115.0]  # mouth_right
    ], dtype=np.float32)

    @cached_property
    def _face_detection_net(self):
        device = "GPU:0" if tf1.test.is_gpu_available() else "CPU:0"
        # return MTCNN(
        #     min_face_size=self.FACE_MIN_SIZE,
        #     scale_factor=self.SCALE_FACTOR,
        #     steps_threshold=[self.det_threshold_a, self.det_threshold_b, self.det_threshold_c],
        #     device="GPU:0"
        # )
        return MTCNN(device=device)

    def _estimate_blur(self, img: Array3D) -> float:
        """Estimate blur using Laplacian variance. Higher = sharper."""
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if len(img.shape) == 3 else img
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        return laplacian_var

    def _apply_gamma_correction(self, img: Array3D, gamma: float = 1.2) -> Array3D:
        """Apply gamma correction to brighten dark images."""
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(img, table)

    def _sharpen_image(self, img: Array3D) -> Array3D:
        """Sharpen image using unsharp masking."""
        gaussian = cv2.GaussianBlur(img, (0, 0), 2.0)
        sharpened = cv2.addWeighted(img, 1.5, gaussian, -0.5, 0)
        return sharpened

    def _denoise_image(self, img: Array3D) -> Array3D:
        """Reduce noise while preserving edges."""
        return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)

    def _normalize_lighting(self, img: Array3D) -> Array3D:
        """Normalize lighting using CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
        # Convert to LAB color space
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l)
        
        # Merge channels and convert back to RGB
        lab_clahe = cv2.merge([l_clahe, a, b])
        normalized = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)
        
        return normalized

    def _frontalize_face(self, img: Array3D, landmarks: np.ndarray) -> Tuple[Array3D, bool]:
        """
        Frontalize face using 3D model approximation.
        This warps off-angle faces to appear more frontal.
        """
        if landmarks is None or len(landmarks) != 5:
            return img, False
        
        # Calculate face angle from eye positions
        left_eye = landmarks[0]
        right_eye = landmarks[1]
        nose = landmarks[2]
        
        # Estimate yaw (horizontal rotation) from nose position relative to eye center
        eye_center_x = (left_eye[0] + right_eye[0]) / 2
        nose_offset = nose[0] - eye_center_x
        eye_distance = np.linalg.norm(right_eye - left_eye)
        
        # Normalize offset (-1 to 1, where 0 is frontal)
        normalized_offset = nose_offset / (eye_distance / 2) if eye_distance > 0 else 0
        
        # If face is relatively frontal, skip frontalization
        if abs(normalized_offset) < 0.15:
            logger.debug("Face is already frontal, skipping frontalization")
            return img, True
        
        # Apply perspective transform to reduce angle
        # Create a correction warp based on the offset
        h, w = img.shape[:2]
        correction_factor = normalized_offset * 0.3  # Reduced factor for subtle correction
        
        src_pts = np.float32([
            [0, 0],
            [w, 0],
            [0, h],
            [w, h]
        ])
        
        dst_pts = np.float32([
            [w * correction_factor, 0],
            [w - w * correction_factor, 0],
            [w * correction_factor, h],
            [w - w * correction_factor, h]
        ])
        
        matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
        frontalized = cv2.warpPerspective(img, matrix, (w, h), flags=cv2.INTER_LINEAR)
        
        logger.debug(f"Applied frontalization with offset: {normalized_offset:.3f}")
        return frontalized, True

    def _align_face_with_similarity_transform(self, img: Array3D, landmarks: np.ndarray) -> Tuple[Array3D, bool]:
        """
        Align face using similarity transformation (rotation, scale, translation) based on all 5 landmarks.
        Returns aligned image and success flag.
        """
        if landmarks is None or len(landmarks) != 5:
            logger.warning("Invalid landmarks for alignment")
            return img, False
        
        # Ensure landmarks are float32
        src_landmarks = landmarks.astype(np.float32)
        
        # Calculate similarity transform matrix
        transform_matrix = cv2.estimateAffinePartial2D(
            src_landmarks, 
            self.REFERENCE_LANDMARKS,
            method=cv2.LMEDS
        )[0]
        
        if transform_matrix is None:
            logger.warning("Could not compute transformation matrix")
            return img, False
        
        # Apply transformation
        aligned = cv2.warpAffine(
            img, 
            transform_matrix, 
            (self.IMAGE_SIZE, self.IMAGE_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )
        
        logger.debug("Face aligned using 5-point similarity transformation")
        return aligned, True

    def crop_face(self, img: Array3D, box: BoundingBoxDTO) -> Array3D:
        # First crop the face
        cropped = crop_img(img, box)
        
        # Check blur quality
        blur_score = self._estimate_blur(cropped)
        logger.debug(f"Face blur score: {blur_score:.2f} (higher is sharper)")
        
        # Apply aggressive preprocessing
        processed = cropped.copy()
        
        # Step 1: Denoise if image is noisy
        if blur_score < 100:  # Low blur score might indicate noise
            processed = self._denoise_image(processed)
            logger.debug("Applied denoising")
        
        # Step 2: Gamma correction for brightness
        mean_brightness = np.mean(processed)
        if mean_brightness < 100:  # Dark image
            processed = self._apply_gamma_correction(processed, gamma=1.3)
            logger.debug("Applied gamma correction for brightness")
        elif mean_brightness > 180:  # Bright image
            processed = self._apply_gamma_correction(processed, gamma=0.8)
            logger.debug("Applied gamma correction for darkness")
        
        # Step 3: Sharpen if blurry
        if blur_score < 150:
            processed = self._sharpen_image(processed)
            logger.debug("Applied sharpening")
        
        # Step 4: Normalize lighting with CLAHE
        processed = self._normalize_lighting(processed)
        
        # Check if landmarks are available for alignment
        if hasattr(box, 'np_landmarks') and box.np_landmarks is not None and len(box.np_landmarks) == 5:
            # Adjust landmark coordinates to be relative to the cropped image
            adjusted_landmarks = box.np_landmarks.copy()
            adjusted_landmarks[:, 0] -= box.x_min  # Adjust x coordinates
            adjusted_landmarks[:, 1] -= box.y_min  # Adjust y coordinates
            
            # Scale landmarks to match the processed image size if needed
            scale_x = processed.shape[1] / cropped.shape[1]
            scale_y = processed.shape[0] / cropped.shape[0]
            adjusted_landmarks[:, 0] *= scale_x
            adjusted_landmarks[:, 1] *= scale_y
            
            # Step 5: Frontalize face (reduce head pose angle)
            frontalized, success = self._frontalize_face(processed, adjusted_landmarks)
            if success:
                processed = frontalized
            
            # Step 6: Align using all 5 landmarks with similarity transform
            aligned, success = self._align_face_with_similarity_transform(processed, adjusted_landmarks)
            
            if not success:
                logger.warning("Alignment failed, using resize only")
                aligned = squish_img(processed, (self.IMAGE_SIZE, self.IMAGE_SIZE))
        else:
            logger.warning("No landmarks available for 5-point alignment, using resize only")
            aligned = squish_img(processed, (self.IMAGE_SIZE, self.IMAGE_SIZE))
        
        return aligned

    def find_faces(self, img: Array3D, det_prob_threshold: float = None) -> List[BoundingBoxDTO]:
        if det_prob_threshold is None:
            det_prob_threshold = self.det_prob_threshold
        assert 0 <= det_prob_threshold <= 1
        scaler = ImgScaler(self.IMG_LENGTH_LIMIT)
        img = scaler.downscale_img(img)

        if FaceDetection.SKIPPING_FACE_DETECTION:
            bounding_boxes = []
            bounding_boxes.append({
                'box': [0, 0, img.shape[0], img.shape[1]],
                'confidence': 1.0,
                'keypoints': {
                    'left_eye': (),
                    'right_eye': (),
                    'nose': (),
                    'mouth_left': (),
                    'mouth_right': (),
                }
            })
            det_prob_threshold = self.det_prob_threshold
            detect_face_result = bounding_boxes
        else:
            fdn = self._face_detection_net
            detect_face_result = fdn.detect_faces(img)
            logger.debug(f"FaceDetector.find_faces: detect_face_result = {detect_face_result}")         
            
        img_size = np.asarray(img.shape)[0:2]
        bounding_boxes = []
        
        for face in detect_face_result:
            x, y, w, h = face["box"]
            box = BoundingBoxDTO(
                x_min=int(np.maximum(x - (self.left_margin * w), 0)),
                y_min=int(np.maximum(y - (self.top_margin * h), 0)),
                x_max=int(np.minimum(x + w + (self.right_margin * w), img_size[1])),
                y_max=int(np.minimum(y + h + (self.bottom_margin * h), img_size[0])),
                np_landmarks=np.array([list(face['keypoints'][point_name]) for point_name in self.KEYPOINTS_ORDER]),
                probability=face['confidence']
            )
            logger.debug(f"Found: {box}")
            bounding_boxes.append(box)
            
        filtered_bounding_boxes = []
        for box in bounding_boxes:
            box = box.scaled(scaler.upscale_coefficient)
            if box.probability <= det_prob_threshold:
                logger.debug(f'Box filtered out because below threshold ({det_prob_threshold}): {box}')
                continue
            filtered_bounding_boxes.append(box)
        return filtered_bounding_boxes  
    
class Calculator(mixins.CalculatorMixin, base.BasePlugin):
    ml_models = (
        # VGGFace2 training set, 0.9965 LFW accuracy - USING THIS ONE NOW
        ('20180402-114759', '1im5Qq006ZEV_tViKh3cgia_Q4jJ13bRK', (1.1817961, 5.291995557), 0.4),
        # CASIA-WebFace training set, 0.9905 LFW accuracy
        ('20180408-102900', '100w4JIUz44Tkwte9F-wEH0DOFsY-bPaw', (1.1362496, 5.803152427), 0.4),
        # CASIA-WebFace-Masked, 0.9873 LFW, 0.9667 LFW-Masked (orig model has 0.9350 on LFW-Masked)
        ('inception_resnetv1_casia_masked', '1FddVjS3JbtUOjgO0kWs43CAh0nJH2RrG', (1.1145709, 4.554903071), 0.6)
    )
    BATCH_SIZE = 25

    @property
    def ml_model_file(self):
        return str(self.ml_model.path / f'{self.ml_model.name}.pb')

    def calc_embedding(self, face_img: Array3D) -> Array3D:
        """Calculate embedding for a single face image."""
        embeddings = self._calculate_embeddings([face_img])
        return embeddings[0]
    
    def calc_embedding_with_flip(self, face_img: Array3D) -> Array3D:
        """
        Calculate embedding with horizontal flip augmentation.
        Returns the average of original and flipped embeddings for more robust matching.
        """
        # Get embedding for original image
        original_embedding = self._calculate_embeddings([face_img])[0]
        
        # Get embedding for horizontally flipped image
        flipped_img = np.fliplr(face_img)
        flipped_embedding = self._calculate_embeddings([flipped_img])[0]
        
        # Average the two embeddings
        avg_embedding = (original_embedding + flipped_embedding) / 2.0
        
        # Normalize to unit length
        norm = np.linalg.norm(avg_embedding)
        if norm > 0:
            avg_embedding = avg_embedding / norm
        
        logger.debug("Calculated embedding with flip augmentation")
        return avg_embedding

    @cached_property
    def _embedding_calculator(self):
        with tf1.Graph().as_default() as graph:
            graph_def = tf1.GraphDef()
            with gfile.FastGFile(self.ml_model_file, 'rb') as f:
                model = f.read()
            graph_def.ParseFromString(model)
            tf1.import_graph_def(graph_def, name='')
            return _EmbeddingCalculator(graph=graph, sess=tf1.Session(graph=graph))

    def _calculate_embeddings(self, cropped_images):
        """Run forward pass to calculate embeddings"""
        prewhitened_images = [prewhiten(img) for img in cropped_images]
        calc_model = self._embedding_calculator
        graph_images_placeholder = calc_model.graph.get_tensor_by_name("input:0")
        graph_embeddings = calc_model.graph.get_tensor_by_name("embeddings:0")
        graph_phase_train_placeholder = calc_model.graph.get_tensor_by_name("phase_train:0")
        embedding_size = graph_embeddings.get_shape()[1]
        image_count = len(prewhitened_images)
        batches_per_epoch = int(math.ceil(1.0 * image_count / self.BATCH_SIZE))
        embeddings = np.zeros((image_count, embedding_size))
        for i in range(batches_per_epoch):  
            start_index = i * self.BATCH_SIZE
            end_index = min((i + 1) * self.BATCH_SIZE, image_count)
            feed_dict = {graph_images_placeholder: prewhitened_images, graph_phase_train_placeholder: False}
            embeddings[start_index:end_index, :] = calc_model.sess.run(
                graph_embeddings, feed_dict=feed_dict)
        return embeddings

class LandmarksDetector(mixins.LandmarksDetectorMixin, base.BasePlugin):
    """ Extract landmarks from FaceDetector results.""" 
class PoseEstimator(mixins.PoseEstimatorMixin, base.BasePlugin):
    """ Estimate head rotation regarding the camera """
    
    @staticmethod
    def landmarks_names_ordered():
        """ List of lanmarks names orderred as in detector """
        return FaceDetector.KEYPOINTS_ORDER
# AuroraFace plugin package requirements.
# Yunet detection uses OpenCV FaceDetectorYN; AuraFace embeddings run via ONNX Runtime.

requirements = (
    'opencv-contrib-python>=4.8.1.78',
    # Pin to CUDA 11.x-compatible build (cu118). Newer ORT wheels may target CUDA 12 and miss libcublasLt.so.12 on this base image.
    'onnxruntime-gpu==1.16.3',
)

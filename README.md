# NARI-SHIELD: Project Setup & Deepfake Detection

NARI-SHIELD is an AI-powered system designed to protect users by identifying manipulated videos and deepfakes. This repository tracks the core progress made so far during Milestone 1.

## Operations Performed So Far

### 1. Project Initialization & Architecture Setup
- Created the core project structure (`core/`, `storage/`, `models/`, `api/`).
- Configured a centralized `config.py` for managing model paths, API settings, and storage configurations.
- Defined the initial API endpoints and models using FastAPI and Pydantic (`api/main.py`, `api/models.py`).

### 2. Deepfake Detector Integration (MesoNet)
- Investigated and tested multiple Deepfake detection models.
- **Implemented MesoNet (Meso4):** Successfully migrated our deepfake detection pipeline to MesoNet (`core/detector.py`).
- **Why MesoNet?** MesoNet specializes in detecting face-swaps and video splices by examining compression artifacts and digital seams, making it highly effective for identifying deepfake videos (our primary threat model).
- The pipeline correctly handles face cropping, 256x256 resizing, normalization, and Meso4 tensor inference.

### 3. AI Image Detector Testing (Bombek1 / SigLIP2 + DINOv2)
- Tested the state-of-the-art `Bombek1/ai-image-detector-siglip-dinov2` ensemble model to see how well it detects modern AI-generated static images (like those from Midjourney/Flux).
- **Findings:** The model correctly identified one highly-realistic AI image but incorrectly classified others (such as identical high-res uploads) as real.
- **Conclusion:** Static AI image detection remains highly inconsistent with current diffusion models. As a result, NARI-SHIELD will remain focused on **video manipulation** and **identity matching** rather than purely static generative art detection.

## Next Steps (Milestone 1)
- **FAISS Identity Matcher:** Implement `core/matcher.py` to extract facial embeddings using DeepFace/ArcFace and compare them against trusted identities using FAISS.
- **Video Processing Pipeline:** Build `core/video_processor.py` to coordinate frame extraction, deepfake scanning, and identity verification across a video stream.

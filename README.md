# SWARAKSHA: Phase 1 Identity Matching

This repository contains the Python-only identity prototype for SWARAKSHA. Given several reference photos of one person and a candidate image, it generates DeepFace ArcFace embeddings and reports whether the person is likely present.

## Scope

- Included: multi-angle face registration, image comparison, cosine similarity, and tests.
- Not included yet: Streamlit, video processing, deepfake classification, FAISS, APIs, or databases.

## Phase 1: Compare Two Images

Install the Python dependencies from this directory in a Python 3.10-3.12 environment:

```bash
python -m pip install -r requirements.txt
```

Then compare a registered person's reference photo with a test image:

```bash
python compare_images.py person_A.jpg test_face.jpg
```

The first run downloads the DeepFace ArcFace and RetinaFace model weights. The command prints:

```text
Verified: True
Similarity: 92.00%
```

The default cosine-similarity match threshold is `0.55` and can be changed for experiments:

```bash
python compare_images.py person_A.jpg test_face.jpg --threshold 0.60
```

This is an identity check only. It does not determine whether an image or video is real, AI-generated, or manipulated. The next implementation step is to save the registered embedding and scan sampled video frames against it.

## Multiple Reference Angles

Use several clear photos of the same person, ideally with different angles and lighting:

```text
reference_faces/
	front.jpg
	left.jpg
	right.jpg
	slight_left.jpg
	slight_right.jpg
```

Create one reusable profile:

```bash
python register_person.py reference_faces registered_faces/person_A.npz
```

Compare any random image against every reference angle:

```bash
python compare_to_person.py registered_faces/person_A.npz random_image.jpg
```

The result uses the strongest reference score:

```text
Person A detected: True
Confidence: 92.00%
Best reference: left.jpg
```

This is intentionally a first prototype. It requires one detectable face in each reference photo and in the candidate image. A high score is identity evidence, not proof of authenticity or consent. For video, the same profile will be applied to sampled frames, recording the timestamp whenever a frame crosses the threshold.


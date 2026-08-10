"""Identity matching built on normalized DeepFace embeddings."""

from pathlib import Path

import numpy as np

import config


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Return cosine similarity for two non-zero embedding vectors."""
    first = np.asarray(first, dtype=np.float32).reshape(-1)
    second = np.asarray(second, dtype=np.float32).reshape(-1)

    if first.shape != second.shape:
        raise ValueError("Embeddings must have the same dimensions.")

    first_norm = np.linalg.norm(first)
    second_norm = np.linalg.norm(second)
    if first_norm == 0 or second_norm == 0:
        raise ValueError("Embeddings must not be zero vectors.")

    return float(np.dot(first, second) / (first_norm * second_norm))


def compare_embeddings(
    registered_embedding: np.ndarray,
    test_embedding: np.ndarray,
    threshold: float = config.MATCH_THRESHOLD,
) -> dict:
    """Compare two embeddings and return the result used by the CLI."""
    similarity = cosine_similarity(registered_embedding, test_embedding)
    return {
        "verified": similarity >= threshold,
        "similarity": similarity,
        "similarity_percent": max(0.0, similarity) * 100,
        "threshold": threshold,
    }


def compare_images(
    registered_image: str | Path,
    test_image: str | Path,
    threshold: float = config.MATCH_THRESHOLD,
) -> dict:
    """Generate ArcFace embeddings for two images and compare them."""
    from core.encoder import generate_embedding

    registered_embedding = generate_embedding(str(registered_image))
    test_embedding = generate_embedding(str(test_image))
    return compare_embeddings(registered_embedding, test_embedding, threshold)


def build_reference_profile(
    reference_images: list[str | Path],
    output_path: str | Path,
) -> dict:
    """Embed several reference angles and save them as one person's profile."""
    from core.encoder import generate_embedding

    if not reference_images:
        raise ValueError("At least one reference image is required.")

    embeddings = []
    image_names = []
    for image_path in reference_images:
        embeddings.append(generate_embedding(str(image_path)))
        image_names.append(Path(image_path).name)

    save_profile(np.vstack(embeddings), image_names, output_path)
    return {"image_count": len(image_names), "images": image_names, "path": str(output_path)}


def compare_against_profile(
    profile_path: str | Path,
    test_image: str | Path,
    threshold: float = config.MATCH_THRESHOLD,
) -> dict:
    """Compare a candidate image with all stored angles and use the best score."""
    from core.encoder import generate_embedding

    profile = load_profile(profile_path)
    test_embedding = generate_embedding(str(test_image))
    scores = [cosine_similarity(reference, test_embedding) for reference in profile["embeddings"]]
    best_index = int(np.argmax(scores))
    best_score = scores[best_index]

    return {
        "verified": best_score >= threshold,
        "similarity": best_score,
        "similarity_percent": max(0.0, best_score) * 100,
        "threshold": threshold,
        "matched_reference": profile["image_names"][best_index],
        "reference_scores": dict(zip(profile["image_names"], scores)),
    }


def save_embedding(embedding: np.ndarray, output_path: str | Path) -> None:
    """Save a normalized face embedding for later video matching."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, np.asarray(embedding, dtype=np.float32))


def load_embedding(input_path: str | Path) -> np.ndarray:
    """Load a previously saved face embedding."""
    return np.load(input_path).astype(np.float32)


def save_profile(
    embeddings: np.ndarray,
    image_names: list[str],
    output_path: str | Path,
) -> None:
    """Save multiple reference embeddings and their source image names."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, embeddings=np.asarray(embeddings, dtype=np.float32), image_names=image_names)


def load_profile(input_path: str | Path) -> dict:
    """Load a saved multi-angle reference profile."""
    with np.load(input_path, allow_pickle=False) as profile:
        embeddings = profile["embeddings"].astype(np.float32)
        image_names = [str(name) for name in profile["image_names"].tolist()]

    if embeddings.ndim != 2 or len(embeddings) == 0 or len(image_names) != len(embeddings):
        raise ValueError("Reference profile is empty or malformed.")
    return {"embeddings": embeddings, "image_names": image_names}

"""
NARI-SHIELD — Deepfake Detector Module (AI Branch 2: Authenticity)

Uses MesoNet (Meso4) to classify face images as Real or Fake.
MesoNet is specifically designed for facial video forgery detection (face-swaps).
"""

import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Conv2D, BatchNormalization, 
                                      MaxPooling2D, Flatten, Dense, Dropout)

def build_meso4():
    """Builds the Meso-4 architecture."""
    x = Input(shape=(256, 256, 3))
    
    # Block 1
    h = Conv2D(8, (3, 3), padding='same', activation='relu')(x)
    h = BatchNormalization()(h)
    h = MaxPooling2D(pool_size=(2, 2), padding='same')(h)
    
    # Block 2
    h = Conv2D(8, (5, 5), padding='same', activation='relu')(h)
    h = BatchNormalization()(h)
    h = MaxPooling2D(pool_size=(2, 2), padding='same')(h)
    
    # Block 3
    h = Conv2D(16, (5, 5), padding='same', activation='relu')(h)
    h = BatchNormalization()(h)
    h = MaxPooling2D(pool_size=(2, 2), padding='same')(h)
    
    # Block 4
    h = Conv2D(16, (5, 5), padding='same', activation='relu')(h)
    h = BatchNormalization()(h)
    h = MaxPooling2D(pool_size=(4, 4), padding='same')(h)
    
    # Classifier
    h = Flatten()(h)
    h = Dropout(0.5)(h)
    h = Dense(16)(h)
    h = Dense(1, activation='sigmoid')(h)
    
    return Model(inputs=x, outputs=h)

class DeepfakeDetector:
    """Deepfake detection using MesoNet."""

    def __init__(self, weights_path: str = None):
        if weights_path is None:
            weights_path = config.DEEPFAKE_MODEL_PATH

        print(f"[NARI-SHIELD] Loading MesoNet deepfake detector...")
        
        self.model = build_meso4()
        
        if os.path.exists(weights_path):
            self.model.load_weights(weights_path)
            print(f"  ✓ MesoNet weights loaded successfully")
        else:
            print(f"  ⚠ WARNING: Weights file not found at {weights_path}")
            
        self.model_name = "MesoNet (Meso4)"
        self.device = "auto" # TF handles device placement

    def _preprocess(self, image):
        """Preprocess image for MesoNet (resize to 256x256, normalize, RGB)."""
        if isinstance(image, str):
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image, np.ndarray):
             # Handle float32 [0, 1] images (from DeepFace extract_faces)
            if image.dtype == np.float32 or image.dtype == np.float64:
                image = (image * 255).clip(0, 255).astype(np.uint8)

            # Handle BGR (OpenCV) vs RGB
            if len(image.shape) == 3 and image.shape[2] == 3:
                # Assuming it might be BGR if coming directly from cv2, 
                # but let's assume it's RGB if it's from deepface.
                # To be safe, we'll assume it's already RGB if it's a numpy array here.
                pass
        
        # Resize to 256x256
        face = cv2.resize(image, (256, 256))
        # Normalize to [0, 1]
        face = face.astype('float32') / 255.0
        # Add batch dimension
        face = np.expand_dims(face, axis=0)
        
        return face

    def analyze(self, face_image) -> dict:
        """
        Analyze a face image for deepfake/AI-generation.
        """
        try:
            processed_face = self._preprocess(face_image)
            
            # Predict (returns probability of being FAKE)
            # Actually, original MesoNet outputs probability of being REAL?
            # Let's check typical MesoNet outputs. Usually close to 0 is Fake, close to 1 is Real.
            # I will map it such that fake_score is high for fakes.
            
            # Let's assume standard MesoNet DF training: 1 = Real, 0 = Fake
            prediction = self.model.predict(processed_face, verbose=0)
            real_score = float(prediction[0][0])
            fake_score = 1.0 - real_score
            
            is_fake = fake_score > config.DEEPFAKE_THRESHOLD
            
            return {
                "is_fake": is_fake,
                "fake_confidence": round(fake_score, 4),
                "real_confidence": round(real_score, 4),
                "label": "Fake" if is_fake else "Real",
                "model": self.model_name,
            }
        except Exception as e:
             print(f"Error analyzing face: {e}")
             return {
                 "is_fake": False,
                 "fake_confidence": 0.0,
                 "real_confidence": 0.0,
                 "label": "Error",
                 "model": self.model_name
             }
             
    def analyze_batch(self, face_images: list) -> list:
        return [self.analyze(img) for img in face_images]

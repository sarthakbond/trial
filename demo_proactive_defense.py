"""
NARI-SHIELD — Proactive Defense Demo

Workflow:
1. Register a protected user's real face in FAISS.
2. Intercept an "uploaded" photo.
3. Check FAISS: Does the uploaded face belong to the protected user?
4. If YES -> Run MesoNet deepfake scanner.
5. If FAKE -> Block the upload.
"""

import os
import sys
import cv2
import config

# Fix for Windows console UnicodeEncodeError (printing checkmarks/emojis)
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

from core.encoder import generate_frame_embeddings, preload_models
from core.matcher import FaceMatcher
from core.detector import DeepfakeDetector

def main():
    print("==================================================")
    print("   NARI-SHIELD: PROACTIVE DEFENSE PIPELINE")
    print("==================================================\n")

    # 1. Initialize Modules
    print("[1/4] Initializing systems...")
    preload_models()
    matcher = FaceMatcher(dimension=512)
    detector = DeepfakeDetector(config.DEEPFAKE_MODEL_PATH)
    
    # 2. Register Protected User
    # Using the first image (real selfie) as the protected user's baseline identity
    protected_user_id = "USER_001_SARTHAK"
    print(f"\n[2/4] Registering Protected User: {protected_user_id}")
    
    real_img_path = r"C:\Users\sarth\.gemini\antigravity\brain\874cc5c9-c376-42b1-ab21-16a691cdb6d5\.user_uploaded\media_1786354410455.png"
    img = cv2.imread(real_img_path)
    if img is None:
        print("Failed to load registration image.")
        return

    # Get embedding for the registration image
    faces = generate_frame_embeddings(img)
    if not faces:
        print("No face found in registration image!")
        return
        
    baseline_emb = faces[0]["embedding"]
    matcher.add_face(protected_user_id, baseline_emb)
    print(f"  ✓ {protected_user_id} successfully registered in FAISS database.")

    # 3. Process a New "Uploaded" File
    print("\n[3/4] Intercepting new upload...")
    # Let's test the pipeline on the second uploaded image (the AI generated one)
    upload_path = r"C:\Users\sarth\.gemini\antigravity\brain\874cc5c9-c376-42b1-ab21-16a691cdb6d5\.user_uploaded\media_1786354706217.jpg"
    print(f"  > Scanning upload: {os.path.basename(upload_path)}")
    
    upload_img = cv2.imread(upload_path)
    uploaded_faces = generate_frame_embeddings(upload_img)
    
    if not uploaded_faces:
        print("  > No faces detected in upload. Upload ALLOWED.")
        return
        
    for i, face_data in enumerate(uploaded_faces):
        print(f"\n  --- Analyzing Face #{i+1} ---")
        emb = face_data["embedding"]
        
        # Step A: Identity Check
        matches = matcher.search(emb, k=1)
        if matches and matches[0].matched:
            matched_id = matches[0].person_id
            print(f"  [IDENTITY] 🚨 MATCH FOUND: This face belongs to protected user '{matched_id}' (Similarity: {matches[0].similarity:.2f})")
            
            # Step B: Deepfake Check (Only because it matched a protected user)
            print(f"  [DEEPFAKE] Running MesoNet forgery detection...")
            
            # We need the original cropped face for MesoNet, but `generate_frame_embeddings` 
            # only returned the embedding and area. We can crop it using the facial_area.
            area = face_data["facial_area"]
            x, y, w, h = area['x'], area['y'], area['w'], area['h']
            face_crop = upload_img[y:y+h, x:x+w]
            
            fake_result = detector.analyze(face_crop)
            print(f"  [DEEPFAKE] Result: {fake_result['is_fake']} (Probability of Fake: {fake_result['fake_confidence']:.2f})")
            
            if fake_result['is_fake']:
                print(f"\n  ❌ ACTION: UPLOAD BLOCKED.")
                print(f"  Reason: Detected synthetic manipulation/deepfake of protected user '{matched_id}'.")
            else:
                print(f"\n  ✅ ACTION: UPLOAD ALLOWED.")
                print(f"  Reason: Face matched protected user '{matched_id}', but image passed authenticity check.")
        else:
            print(f"  [IDENTITY] No match found in protected database. Upload ALLOWED.")

if __name__ == "__main__":
    main()

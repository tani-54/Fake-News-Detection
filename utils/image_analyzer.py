import os
import numpy as np
from PIL import Image, ImageFilter

class ImageAnalyzer:

    def analyse(self, image_path):
        flags = []
        score = 0.0

        try:
            img = Image.open(image_path).convert("RGB")
            arr = np.array(img)
        except Exception as e:
            return {
                "verdict": "ERROR",
                "confidence": "Low",
                "fake_probability": 0.5,
                "flags": [str(e)]
            }

        width, height = img.size
        pixels = width * height

        # ================= CHECK 1: SIZE =================
        if pixels < 10000:
            flags.append("Very low resolution image")
            score += 0.2

        # ================= CHECK 2: BLUR =================
        gray = np.mean(arr, axis=2)
        edges = Image.fromarray(gray.astype("uint8")).filter(ImageFilter.FIND_EDGES)
        edge_density = np.mean(np.array(edges) > 20)

        if edge_density < 0.05:
            flags.append("Low detail (possibly blurred or generated)")
            score += 0.2

        # ================= CHECK 3: BRIGHTNESS =================
        brightness = np.mean(arr)
        if brightness < 30 or brightness > 220:
            flags.append("Extreme brightness levels")
            score += 0.1

        # ================= FINAL SCORE =================
        fake_prob = min(score, 0.9)

        if fake_prob > 0.5:
            verdict = "LIKELY FAKE"
        elif fake_prob < 0.3:
            verdict = "LIKELY REAL"
        else:
            verdict = "UNCERTAIN"

        if len(flags) == 0:
            confidence = "Low"
        elif len(flags) <= 2:
            confidence = "Medium"
        else:
            confidence = "High"

        return {
            "verdict": verdict,
            "confidence": confidence,
            "fake_probability": round(fake_prob, 3),
            "flags": flags if flags else ["No major issues detected"],
            "details": {
                "width": width,
                "height": height,
                "brightness": round(float(brightness), 2),
                "edge_density": round(float(edge_density), 3)
            }
        }
import os
import cv2
import numpy as np


def segment_and_save(image_path, output_dir, base_name):
    print(f"\n🔍 Processing: {image_path}")

    image = cv2.imread(image_path)
    if image is None:
        print("❌ Could not read image")
        return None

    # ==============================
    # 1️⃣ PREPROCESSING
    # ==============================

    # Denoising
    denoised = cv2.fastNlMeansDenoisingColored(
        image, None, 10, 10, 7, 21
    )

    # CLAHE
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    preprocessed = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    # Sharpening
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    preprocessed = cv2.filter2D(preprocessed, -1, kernel)

    preprocessed_path = os.path.join(
        output_dir, f"{base_name}_preprocessed.jpg"
    )
    cv2.imwrite(preprocessed_path, preprocessed)

    # ==============================
    # 2️⃣ SEGMENTATION
    # ==============================

    gray = cv2.cvtColor(preprocessed, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    mask_path = os.path.join(
        output_dir, f"{base_name}_mask.jpg"
    )
    cv2.imwrite(mask_path, mask)

    # ==============================
    # 3️⃣ CONTOUR DETECTION
    # ==============================

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        print("⚠️ No contours found")
        return None

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)

    if area < 100:
        print("⚠️ Area too small")
        return None

    x, y, w, h = cv2.boundingRect(largest)

    # ==============================
    # 4️⃣ VISUAL SEGMENTATION OUTPUTS
    # ==============================

    # Bounding box visualization
    boxed = preprocessed.copy()
    cv2.rectangle(boxed, (x, y), (x + w, y + h), (0, 255, 0), 2)

    boxed_path = os.path.join(
        output_dir, f"{base_name}_segmented_box.jpg"
    )
    cv2.imwrite(boxed_path, boxed)

    # Masked lesion
    masked = cv2.bitwise_and(
        preprocessed, preprocessed, mask=mask
    )

    masked_path = os.path.join(
        output_dir, f"{base_name}_masked.jpg"
    )
    cv2.imwrite(masked_path, masked)

    # ==============================
    # 5️⃣ FINAL CROP (CNN INPUT)
    # ==============================

    lesion_crop = preprocessed[y:y + h, x:x + w]
    final_path = os.path.join(
        output_dir, f"{base_name}_final.jpg"
    )
    cv2.imwrite(final_path, lesion_crop)

    print("✅ Segmentation complete")

    return {
        "preprocessed": preprocessed_path,
        "mask": mask_path,
        "boxed": boxed_path,
        "masked": masked_path,
        "final": final_path
    }


# ======================================
# Run for dataset processing (optional)
# ======================================
if __name__ == "__main__":

    cancer_dir = "data/original_images/CANCER"
    non_cancer_dir = "data/original_images/NON CANCER"
    output_dir = "data/segmented_lesions"
    os.makedirs(output_dir, exist_ok=True)

    print("\n🔁 Processing CANCER images")
    for file in os.listdir(cancer_dir):
        if file.lower().endswith((".jpg", ".png", ".jpeg")):
            name = "M_" + os.path.splitext(file)[0]
            path = os.path.join(cancer_dir, file)
            segment_and_save(path, output_dir, name)

    print("\n🔁 Processing NON-CANCER images")
    for file in os.listdir(non_cancer_dir):
        if file.lower().endswith((".jpg", ".png", ".jpeg")):
            name = "B_" + os.path.splitext(file)[0]
            path = os.path.join(non_cancer_dir, file)
            segment_and_save(path, output_dir, name)

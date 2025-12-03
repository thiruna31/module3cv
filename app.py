import os
import cv2
import glob
import numpy as np
import shutil
from flask import Flask, render_template, request

UPLOAD_FOLDER = 'static'
TEMPLATES_DIR = 'dataset'
SCENE_SOURCE = 'dataset/test_scene.jpg'
MATCH_THRESHOLD = 0.3  
MIN_OBJECT_SIZE = 50 

IGNORE_FILES = [
    'test_scene.jpg', 
    'task2_source.jpg', 
    'task1_result.jpg', 
    'result.jpg',
    'original_scene.jpg',
    '.DS_Store'
]

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    original_display = None
    processed_display = None

    static_scene_path = os.path.join(UPLOAD_FOLDER, 'original_scene.jpg')
    if os.path.exists(SCENE_SOURCE):
        shutil.copy(SCENE_SOURCE, static_scene_path)
        original_display = static_scene_path
    else:
        print(f"ERROR: Scene image not found at {SCENE_SOURCE}. Please place it in the 'dataset' folder.")

    if request.method == 'POST' and os.path.exists(SCENE_SOURCE):
        processed_path = process_image_and_blur(SCENE_SOURCE)
        processed_display = processed_path

    return render_template('index.html', original=original_display, processed=processed_display)

def process_image_and_blur(image_path):

    print(f"--- Processing Scene: {image_path} ---")
    main_img = cv2.imread(image_path)
    if main_img is None:
        print("ERROR: Could not read main scene image.")
        return None
        
    gray_main = cv2.cvtColor(main_img, cv2.COLOR_BGR2GRAY)
    final_img = main_img.copy()

    all_files = glob.glob(os.path.join(TEMPLATES_DIR, "*"))
    matched_templates = []

    for t_path in all_files:
        t_name = os.path.basename(t_path)

        if t_name in IGNORE_FILES or not t_name.lower().endswith(('.jpg', '.png', '.jpeg')):
            continue

        template = cv2.imread(t_path)
        if template is None:
            print(f"Skipping {t_name}: Cannot read file.")
            continue
        
        gray_temp = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        (tH, tW) = gray_temp.shape[:2]

        if tH >= gray_main.shape[0] or tW >= gray_main.shape[1]:
            print(f"Skipping {t_name}: Template too large.")
            continue

        best_match = None
        scales = np.linspace(0.4, 0.05, 100)

        for scale in scales:
            resized_w = int(tW * scale)
            resized_h = int(tH * scale)

            if (resized_w > gray_main.shape[1] or 
                resized_h > gray_main.shape[0] or 
                resized_w < MIN_OBJECT_SIZE or 
                resized_h < MIN_OBJECT_SIZE):
                continue

            try:
                resized_t = cv2.resize(gray_temp, (resized_w, resized_h))
                res = cv2.matchTemplate(gray_main, resized_t, cv2.TM_CCOEFF_NORMED)
                (_, max_val, _, max_loc) = cv2.minMaxLoc(res)
            except cv2.error:
                continue

            if best_match is None or max_val > best_match[0]:
                best_match = (max_val, max_loc, resized_w, resized_h, scale)

        if best_match is None or best_match[0] < MATCH_THRESHOLD:
            quick_scale = 0.15
            resized_w = int(tW * quick_scale)
            resized_h = int(tH * quick_scale)

            if resized_w < gray_main.shape[1] and resized_h < gray_main.shape[0]:
                try:
                    resized_t = cv2.resize(gray_temp, (resized_w, resized_h))
                    res = cv2.matchTemplate(gray_main, resized_t, cv2.TM_CCOEFF_NORMED)
                    (_, max_val, _, max_loc) = cv2.minMaxLoc(res)

                    if best_match is None or max_val > best_match[0]:
                        best_match = (max_val, max_loc, resized_w, resized_h, quick_scale)
                except:
                    pass

        if best_match:
            (score, (x, y), w, h, scale) = best_match

            if score >= MATCH_THRESHOLD:
                is_overlap = False
                for px, py, pw, ph in matched_templates:

                    xA = max(x, px)
                    yA = max(y, py)
                    xB = min(x + w, px + pw)
                    yB = min(y + h, py + ph)

                    interArea = max(0, xB - xA) * max(0, yB - yA)
                    boxAArea = w * h
                    boxBArea = pw * ph
                    iou = interArea / float(boxAArea + boxBArea - interArea)

                    if iou > 0.6:
                        is_overlap = True
                        break

                if not is_overlap:

                    print(f"Blurring {t_name} | Score {score:.2f} | Scale {scale:.2f}")
                    matched_templates.append((x, y, w, h))

                    roi = final_img[y:y+h, x:x+w]

                    blur_kernel = max(51, min(w, h) // 10)
                    if blur_kernel % 2 == 0:
                        blur_kernel += 1

                    blurred_roi = cv2.GaussianBlur(roi, (blur_kernel, blur_kernel), 30)
                    final_img[y:y+h, x:x+w] = blurred_roi

                    cv2.rectangle(final_img, (x, y), (x + w, y + h), (0, 0, 255), 3)

            else:
                print(f"Skipping {t_name}: Low score {score:.2f}")

    result_path = os.path.join(UPLOAD_FOLDER, 'result.jpg')
    cv2.imwrite(result_path, final_img)
    print("--- Processing Complete ---")
    return result_path


# ---------------------------
# 🔥 FINAL FIX FOR RENDER
# ---------------------------
if __name__ == '__main__':
    app.run(host="0.0.0.0", port=10000)

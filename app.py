import cv2
import numpy as np
import os
import glob
from flask import Flask, render_template, abort, send_from_directory, request, redirect, url_for, flash

app = Flask(__name__)
app.secret_key = 'super_secret_key_for_flask_flash'

# Directories
DATASET_DIR = 'dataset'
ARUCO_DATASET_DIR = 'dataset_aruco'
OUTPUT_DIR = os.path.join('static', 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp')


# -------------------------------------------------------------
# Helper: Get Sorted Images
# -------------------------------------------------------------
def get_sorted_images(folder):
    images = []
    for ext in ALLOWED_EXTENSIONS:
        images.extend(glob.glob(os.path.join(folder, f"*{ext}")))

    return sorted(
        [os.path.basename(p) for p in images if os.path.isfile(p)],
        key=lambda x: os.path.getmtime(os.path.join(folder, x)),
        reverse=True
    )


# -------------------------------------------------------------
# Process Normal Dataset Image
# -------------------------------------------------------------
def process_and_save_image(filename):
    input_path = os.path.join(DATASET_DIR, filename)
    if not os.path.exists(input_path):
        return None

    output_name_base = os.path.splitext(filename)[0]
    output_paths = {
        "original": os.path.join(OUTPUT_DIR, f"{output_name_base}_original.jpg"),
        "magnitude": os.path.join(OUTPUT_DIR, f"{output_name_base}_magnitude.jpg"),
        "angle": os.path.join(OUTPUT_DIR, f"{output_name_base}_angle.jpg"),
        "log": os.path.join(OUTPUT_DIR, f"{output_name_base}_log.jpg"),
        "edges": os.path.join(OUTPUT_DIR, f"{output_name_base}_edges.jpg"),
        "corners": os.path.join(OUTPUT_DIR, f"{output_name_base}_corners.jpg"),
        "boundary": os.path.join(OUTPUT_DIR, f"{output_name_base}_boundary.jpg"),
    }

    # Skip if already processed
    if os.path.exists(output_paths["boundary"]):
        return output_name_base

    frame = cv2.imread(input_path)
    if frame is None:
        return None

    # Resize
    h, w = 360, 480
    frame_small = cv2.resize(frame, (w, h))

    gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Save original
    cv2.imwrite(output_paths["original"], frame_small)

    # Sobel: magnitude + angle
    sobelx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=5)

    magnitude = cv2.magnitude(sobelx, sobely)
    angle = cv2.phase(sobelx, sobely)

    mag_display = cv2.convertScaleAbs(magnitude)
    angle_display = cv2.normalize(angle, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

    cv2.imwrite(output_paths["magnitude"], mag_display)
    cv2.imwrite(output_paths["angle"], angle_display)

    # Laplacian (LoG)
    log = cv2.Laplacian(blur, cv2.CV_64F, ksize=5)
    log_display = cv2.convertScaleAbs(log)
    cv2.imwrite(output_paths["log"], log_display)

    # Canny edges
    edges = cv2.Canny(blur, 100, 200)
    cv2.imwrite(output_paths["edges"], edges)

    # Harris corners
    gray_float = np.float32(gray)
    dst = cv2.cornerHarris(gray_float, 2, 3, 0.04)
    dst = cv2.dilate(dst, None)

    corner_img = frame_small.copy()
    corner_img[dst > 0.01 * dst.max()] = [0, 0, 255]
    cv2.imwrite(output_paths["corners"], corner_img)

    # Boundary detection
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boundary_img = frame_small.copy()

    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(boundary_img, [largest], -1, (0, 255, 0), 3)

    cv2.imwrite(output_paths["boundary"], boundary_img)

    return output_name_base


# -------------------------------------------------------------
# Process ArUco Dataset
# -------------------------------------------------------------
def process_and_save_aruco(filename):
    input_path = os.path.join(ARUCO_DATASET_DIR, filename)
    if not os.path.exists(input_path):
        return None

    output_name_base = os.path.splitext(filename)[0] + "_aruco"

    output_paths = {
        "original": os.path.join(OUTPUT_DIR, f"{output_name_base}_original.jpg"),
        "segmented": os.path.join(OUTPUT_DIR, f"{output_name_base}_segmented.jpg"),
    }

    frame = cv2.imread(input_path)
    if frame is None:
        return None

    frame = cv2.resize(frame, (640, 480))
    cv2.imwrite(output_paths["original"], frame)

    # ArUco detection
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)

    corners, ids, rejected = detector.detectMarkers(frame)

    segmented = frame.copy()

    if ids is not None and len(ids) > 0:
        cv2.aruco.drawDetectedMarkers(segmented, corners, ids)

        all_corners = np.concatenate([c[0] for c in corners], axis=0).astype(np.float32)

        if all_corners.shape[0] >= 3:
            hull = cv2.convexHull(all_corners)
            cv2.polylines(segmented, [hull.astype(int)], True, (0, 255, 0), 3)

    cv2.imwrite(output_paths["segmented"], segmented)

    return output_name_base


# -------------------------------------------------------------
# Routes
# -------------------------------------------------------------
@app.route('/')
def index():
    files = get_sorted_images(DATASET_DIR)
    aruco_files = get_sorted_images(ARUCO_DATASET_DIR)
    msg = request.args.get("msg", "")
    return render_template("index.html", filenames=files, aruco_filenames=aruco_files, status_message=msg)


@app.route('/view/<filename>')
def view_image(filename):
    output_name = process_and_save_image(filename)
    if output_name is None:
        flash(f"Image '{filename}' cannot be processed.", "error")
        return redirect(url_for("index", msg="Invalid image."))
    return render_template("result.html", output_name=output_name)


@app.route('/aruco')
def index_aruco():
    files = get_sorted_images(ARUCO_DATASET_DIR)
    msg = request.args.get("msg", "")
    return render_template("aruco_index.html", filenames=files, status_message=msg)


@app.route('/view_aruco/<filename>')
def view_aruco(filename):
    output_name = process_and_save_aruco(filename)
    if output_name is None:
        flash(f"ArUco image '{filename}' cannot be processed.", "error")
        return redirect(url_for("index_aruco", msg="Invalid ArUco image."))
    return render_template("aruco_result.html", output_name=output_name)


@app.route('/download/<output_file>')
def download_output(output_file):
    path = os.path.join(OUTPUT_DIR, output_file)
    if not os.path.exists(path):
        abort(404)
    return send_from_directory(OUTPUT_DIR, output_file, as_attachment=True)


# Custom 404 Page
@app.errorhandler(404)
def not_found(e):
    msg = getattr(e, "description", "Resource not found.")
    return render_template("error.html", message=msg), 404


# Run Flask App
if __name__ == '__main__':
    app.run(debug=True)

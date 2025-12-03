Module 3 — Image Gradients, Keypoints, Contours, and Marker-Based Segmentation


1. Overview
This repository includes all code, dataset resources, and a Flask-based web application for module3.
The project works for both edge and corner detection as well as ArUco marker-based segmentation on a custom dataset.
All scripts are implemented in Python using OpenCV for computer vision tasks and Flask for the web interface.

2. Dataset
10 images of the same physical object captured from different angles and distances.

Images are stored in the dataset/ (main tasks) and static/dataset_aruco/ (marker segmentation) folders.

Dataset can be replaced with your own 10-image set, provided naming conventions are preserved (e.g., img01.jpg ... img10.jpg).

4. Requirements and Setup
4.1. Environment
Python 3.7+

Recommended: Use a virtual environment

4.2. Installation
bash
python3 -m venv venv
source venv/bin/activate   or venv\Scripts\activate 
pip install -r requirements.txt
4.3. Run the Web Application
bash
python app.py
http://127.0.0.1:5000/
5. Application Workflow
5.1. Dataset Preparation
Store your 10 evaluation images in dataset/ and/or static/dataset_aruco/.

5.2. Functions & Assignments
Exercise 1: Computes and saves magnitude and angle of gradients for each dataset image.

Exercise 2: Applies Laplacian of Gaussian filter and compares with gradient images.

Exercise 3: Detects and visualizes edge (Canny) and corner (Harris) keypoints for each image.

Exercise 4: Finds object boundary/contour in the image (no ML/DL, classical OpenCV only).

Exercise 5: Detects and visualizes region boundaries on NON-RECTANGULAR objects using ArUco marker segmentation.

Extension: SAM2 segmentation model results should be run separately and visually compared to the marker-based method (screenshots, results appended in report).

5.3. Web Demo & Visualization
Start the Flask app as above.

Use the web dashboard to:

Browse dataset images and process results for each part (tabs or sidebar for navigation)

Upload or swap dataset images as needed

View outputs for: gradient magnitude, gradient angle, LoG, edges, corners, contours, and both original/segmented ArUco outputs

6. Output & Results
Outputs stored in:
static/output/

For each input, the following images are generated for review:

Gradient Magnitude & Angle

LoG Filtered Output

Edge Keypoints (Canny)

Corner Keypoints (Harris)

Largest Contour

ArUco Marker Detection (Original & Segmented with Convex Hull)


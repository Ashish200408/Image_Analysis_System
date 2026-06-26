"""
OpenCV Module Demonstration Application
========================================
Demonstrates the following cv2 modules:
  - core       : Image properties (shape, size, dtype)
  - imgcodecs  : imread / imwrite
  - highgui    : imshow / waitKey / destroyAllWindows
  - imgproc    : Color conversion, Gaussian blur, Canny edge detection
  - videoio    : Webcam capture via VideoCapture
  - features2d : ORB keypoint detection and descriptor extraction
  - objdetect  : Haar cascade face detection
  - dnn        : MobileNet-SSD object detection

Usage:
  python main.py
"""

import os
import sys
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox

# -- Paths ----------------------------------------------------------------------
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR    = os.path.join(BASE_DIR, "outputs")
MODELS_DIR     = os.path.join(BASE_DIR, "models")

HAAR_CASCADE   = os.path.join(MODELS_DIR, "haarcascade_frontalface_default.xml")
DNN_PROTOTXT   = os.path.join(MODELS_DIR, "MobileNetSSD_deploy.prototxt")
DNN_CAFFEMODEL = os.path.join(MODELS_DIR, "MobileNetSSD_deploy.caffemodel")

# MobileNet-SSD class labels (PASCAL VOC 2007)
DNN_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
    "dog", "horse", "motorbike", "person", "pottedplant",
    "sheep", "sofa", "train", "tvmonitor",
]

DNN_CONFIDENCE_THRESHOLD = 0.4   # Only show detections above this score


# ==============================================================================
# 1. FILE UPLOAD -- tkinter.filedialog
# ==============================================================================
def select_image() -> str:
    """
    Open a native file-browser dialog and let the user pick an image.

    Uses tkinter.filedialog so there is no dependency on any additional GUI
    framework.  The root window is hidden immediately after the dialog closes.

    Returns
    -------
    str
        Absolute path to the selected image file, or an empty string if the
        user cancelled.
    """
    root = tk.Tk()
    root.withdraw()                     # Hide the blank Tk window
    root.attributes("-topmost", True)   # Keep dialog on top

    file_path = filedialog.askopenfilename(
        title="Select an image file",
        filetypes=[
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif *.webp"),
            ("All files",   "*.*"),
        ],
    )
    root.destroy()
    return file_path


# ==============================================================================
# 2. IMAGE LOADING & DISPLAY  -- cv2 modules: imgcodecs, highgui
# ==============================================================================
def load_and_display_image(image_path: str) -> np.ndarray:
    """
    Load an image from disk (imgcodecs) and display it (highgui).

    cv2.imread()  -> imgcodecs module
    cv2.imshow()  -> highgui  module
    cv2.waitKey() -> highgui  module

    Parameters
    ----------
    image_path : str
        Path to the image file.

    Returns
    -------
    np.ndarray
        The loaded BGR image array.

    Raises
    ------
    FileNotFoundError
        If the path does not point to a readable image.
    """
    print(f"\n[imgcodecs] Reading image: {image_path}")
    image = cv2.imread(image_path)  # imgcodecs: decode image from disk

    if image is None:
        raise FileNotFoundError(
            f"cv2.imread() returned None for path: {image_path}\n"
            "Make sure the file exists and is a supported image format."
        )

    # highgui: show the image in a named window
    cv2.imshow("Original Image [highgui]", image)
    print("[highgui] Displaying original image. Press any key in the window to continue …")
    cv2.waitKey(0)  # Wait indefinitely until any key is pressed
    return image


# ==============================================================================
# 3. IMAGE PROPERTIES -- cv2 module: core
# ==============================================================================
def print_image_properties(image: np.ndarray) -> None:
    """
    Print basic image metadata to the console.

    NumPy arrays returned by cv2.imread() expose metadata that corresponds to
    OpenCV's core module concepts (Mat properties).

    Demonstrated attributes
    -----------------------
    shape : (height, width[, channels])
    size  : total number of elements  (height x width x channels)
    dtype : data type of each element (typically uint8)
    """
    print("\n" + "=" * 50)
    print("[core] Image Properties")
    print("=" * 50)
    print(f"  Shape (H x W x C) : {image.shape}")
    print(f"  Size  (total px)  : {image.size}")
    print(f"  Dtype             : {image.dtype}")
    if len(image.shape) == 3:
        h, w, c = image.shape
        print(f"  Dimensions        : {w} px wide x {h} px tall, {c} channels")
    print("=" * 50)


# ==============================================================================
# 4. IMAGE PROCESSING -- cv2 module: imgproc
# ==============================================================================
def process_image(image: np.ndarray) -> dict:
    """
    Apply a series of imgproc operations and display each result.

    cv2.cvtColor()     -> color-space conversion
    cv2.GaussianBlur() -> smoothing / noise reduction
    cv2.Canny()        -> edge detection

    Parameters
    ----------
    image : np.ndarray
        Original BGR image.

    Returns
    -------
    dict
        Keys: 'gray', 'blurred', 'edges' -- each value is an np.ndarray.
    """
    print("\n[imgproc] Applying image processing pipeline …")

    # -- Grayscale conversion --------------------------------------------------------------------------------------------
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # imgproc: color conversion
    cv2.imshow("Grayscale [imgproc: cvtColor]", gray)
    print("  [OK] Converted to grayscale (cv2.cvtColor).")

    # -- Gaussian blur --------------------------------------------------------------------------------------------------------
    # ksize=(15,15): larger kernel -> more smoothing
    # sigmaX=0: auto-calculate sigma from kernel size
    blurred = cv2.GaussianBlur(gray, (15, 15), sigmaX=0)  # imgproc: blur
    cv2.imshow("Gaussian Blur [imgproc: GaussianBlur]", blurred)
    print("  [OK] Applied Gaussian blur (cv2.GaussianBlur, kernel 15x15).")

    # -- Canny edge detection ------------------------------------------------------------------------------------------
    # threshold1=50 : lower hysteresis threshold
    # threshold2=150 : upper hysteresis threshold
    edges = cv2.Canny(blurred, threshold1=50, threshold2=150)  # imgproc: edges
    cv2.imshow("Canny Edges [imgproc: Canny]", edges)
    print("  [OK] Detected edges (cv2.Canny, thresholds 50/150).")

    print("[highgui] Press any key in any window to continue …")
    cv2.waitKey(0)

    return {"gray": gray, "blurred": blurred, "edges": edges}


# ==============================================================================
# 5. FEATURE DETECTION -- cv2 module: features2d
# ==============================================================================
def detect_features(image: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """
    Detect ORB keypoints and draw them on the image.

    cv2.ORB_create()      -> create ORB detector  (features2d)
    orb.detectAndCompute() -> keypoints + descriptors
    cv2.drawKeypoints()   -> visualise keypoints   (features2d)

    Parameters
    ----------
    image : np.ndarray
        Original BGR image (used for coloured output).
    gray  : np.ndarray
        Grayscale version of the image (ORB works on single-channel input).

    Returns
    -------
    np.ndarray
        BGR image with drawn keypoints.
    """
    print("\n[features2d] Running ORB feature detection …")

    # Create ORB detector with up to 500 keypoints
    orb = cv2.ORB_create(nfeatures=500)  # features2d

    # Detect keypoints and compute descriptors in one call
    keypoints, descriptors = orb.detectAndCompute(gray, mask=None)
    print(f"  [OK] Detected {len(keypoints)} ORB keypoints.")

    # Draw keypoints: DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS draws
    # orientation and scale of each keypoint as a circle with a line.
    kp_image = cv2.drawKeypoints(
        image,
        keypoints,
        outImage=None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,  # features2d flag
    )
    cv2.imshow("ORB Keypoints [features2d]", kp_image)
    print("[highgui] Press any key in any window to continue …")
    cv2.waitKey(0)

    return kp_image


# ==============================================================================
# 6. FACE DETECTION -- cv2 module: objdetect
# ==============================================================================
def detect_faces(image: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """
    Detect faces using a Haar Cascade classifier and draw bounding boxes.

    cv2.CascadeClassifier()           -> load classifier  (objdetect)
    classifier.detectMultiScale()     -> run detection    (objdetect)

    The Haar cascade XML file is looked up in the following order:
      1. models/haarcascade_frontalface_default.xml   (local copy)
      2. OpenCV's own data directory (cv2.data.haarcascades)

    Parameters
    ----------
    image : np.ndarray
        Original BGR image.
    gray  : np.ndarray
        Grayscale version of the image.

    Returns
    -------
    np.ndarray
        Copy of the original image with face bounding boxes drawn.
    """
    print("\n[objdetect] Running Haar cascade face detection …")

    # Resolve cascade file path ----------------------------------------------
    cascade_path = HAAR_CASCADE
    if not os.path.isfile(cascade_path):
        # Fall back to OpenCV's bundled data directory
        bundled = os.path.join(
            cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
        )
        if os.path.isfile(bundled):
            cascade_path = bundled
            print(f"  [INFO] Using bundled cascade: {bundled}")
        else:
            print(
                "  [ERROR] Haar cascade file not found.\n"
                "    Expected at: models/haarcascade_frontalface_default.xml\n"
                "    Or install opencv-python which ships the cascade automatically."
            )
            return image.copy()

    # Load classifier (objdetect)
    face_cascade = cv2.CascadeClassifier(cascade_path)  # objdetect

    # Detect faces
    # scaleFactor=1.1 : image is reduced by 10 % each scale step
    # minNeighbors=5  : minimum neighbour rectangles to retain a detection
    # minSize         : minimum object size in pixels
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )

    face_image = image.copy()
    if len(faces) == 0:
        print("  [INFO] No faces detected in this image.")
    else:
        print(f"  [OK] Detected {len(faces)} face(s).")
        for (x, y, w, h) in faces:
            # Draw a green rectangle around each face
            cv2.rectangle(face_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                face_image, "Face",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2,
            )

    cv2.imshow("Face Detection [objdetect]", face_image)
    print("[highgui] Press any key in any window to continue …")
    cv2.waitKey(0)

    return face_image


# ==============================================================================
# 7. DNN OBJECT DETECTION -- cv2 module: dnn
# ==============================================================================
def detect_objects_dnn(image: np.ndarray) -> np.ndarray:
    """
    Run MobileNet-SSD inference using OpenCV's DNN module.

    Model files required (place in models/ directory):
      • MobileNetSSD_deploy.prototxt   -- network architecture
      • MobileNetSSD_deploy.caffemodel -- pre-trained weights

    Download links:
      Prototxt  : https://github.com/chuanqi305/MobileNet-SSD/blob/master/MobileNetSSD_deploy.prototxt
      Caffemodel: https://drive.google.com/uc?export=download&id=0B3gersZ2cHIxRm5PMWRoTkdHdHc
      (or use the raw GitHub URL / any mirror hosting the official Caffe model)

    cv2.dnn.readNetFromCaffe() -> load Caffe model  (dnn)
    cv2.dnn.blobFromImage()    -> pre-process image (dnn)
    net.forward()              -> run inference     (dnn)

    Parameters
    ----------
    image : np.ndarray
        Original BGR image.

    Returns
    -------
    np.ndarray
        Copy of the original image with bounding boxes and labels drawn,
        or the original image unchanged if the model files are missing.
    """
    print("\n[dnn] Running MobileNet-SSD object detection …")

    # -- Check model files exist ----------------------------------------------
    missing = []
    if not os.path.isfile(DNN_PROTOTXT):
        missing.append(DNN_PROTOTXT)
    if not os.path.isfile(DNN_CAFFEMODEL):
        missing.append(DNN_CAFFEMODEL)

    if missing:
        print("  [ERROR] DNN model file(s) not found:")
        for f in missing:
            print(f"      {f}")
        print(
            "\n  -- How to obtain the MobileNet-SSD model files --------------\n"
            "  1. Prototxt (network definition):\n"
            "     https://github.com/chuanqi305/MobileNet-SSD/blob/master/"
            "MobileNetSSD_deploy.prototxt\n"
            "     -> Click 'Raw', save as  models/MobileNetSSD_deploy.prototxt\n\n"
            "  2. Caffemodel (pre-trained weights):\n"
            "     https://drive.google.com/uc?export=download&id=0B3gersZ2cHIxRm5PMWRoTkdHdHc\n"
            "     -> Save as  models/MobileNetSSD_deploy.caffemodel\n"
            "  --------------------------------------------------------------\n"
            "  Skipping DNN detection step."
        )
        return image.copy()

    # -- Load network (dnn module) --------------------------------------------
    print("  Loading MobileNet-SSD model …")
    net = cv2.dnn.readNetFromCaffe(DNN_PROTOTXT, DNN_CAFFEMODEL)  # dnn

    # -- Pre-process the input image ------------------------------------------
    # blobFromImage normalises pixel values: (pixel - mean) * scale
    # size=(300, 300) : MobileNet-SSD input size
    # scalefactor     : 1/127.5  (maps [0,255] -> [0,2])
    # mean            : (127.5, 127.5, 127.5) subtracted per channel
    blob = cv2.dnn.blobFromImage(
        cv2.resize(image, (300, 300)),
        scalefactor=1 / 127.5,
        size=(300, 300),
        mean=(127.5, 127.5, 127.5),
        swapRB=True,  # OpenCV uses BGR; the model expects RGB
    )
    net.setInput(blob)  # dnn: feed the blob to the network

    # -- Forward pass ---------------------------------------------------------
    detections = net.forward()  # dnn: run inference
    # detections shape: (1, 1, N, 7)
    # Each row: [batch_id, class_id, confidence, x1, y1, x2, y2]
    #           coordinates are normalised to [0, 1]

    dnn_image = image.copy()
    h, w = image.shape[:2]
    detection_count = 0

    for i in range(detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])
        if confidence < DNN_CONFIDENCE_THRESHOLD:
            continue  # Skip low-confidence detections

        class_id = int(detections[0, 0, i, 1])
        label    = DNN_CLASSES[class_id] if class_id < len(DNN_CLASSES) else "unknown"

        # Un-normalise bounding box coordinates
        x1 = int(detections[0, 0, i, 3] * w)
        y1 = int(detections[0, 0, i, 4] * h)
        x2 = int(detections[0, 0, i, 5] * w)
        y2 = int(detections[0, 0, i, 6] * h)

        # Draw bounding box (blue) and label
        cv2.rectangle(dnn_image, (x1, y1), (x2, y2), (255, 100, 0), 2)
        text = f"{label}: {confidence:.2f}"
        cv2.putText(
            dnn_image, text,
            (x1, max(y1 - 10, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 100, 0), 2,
        )
        print(f"  [OK] Detected '{label}' with confidence {confidence:.2f}")
        detection_count += 1

    if detection_count == 0:
        print("  [INFO] No objects detected above the confidence threshold.")

    cv2.imshow("DNN Object Detection [dnn]", dnn_image)
    print("[highgui] Press any key in any window to continue …")
    cv2.waitKey(0)

    return dnn_image


# ==============================================================================
# 8. WEBCAM VIDEO CAPTURE -- cv2 module: videoio
# ==============================================================================
def capture_webcam() -> None:
    """
    Open the default webcam and display a live feed until 'q' is pressed.

    cv2.VideoCapture() -> videoio module
    cap.read()         -> read a single frame
    cap.release()      -> release the device handle
    """
    print("\n[videoio] Opening webcam (device index 0) …")
    print("  Press  'q'  in the webcam window to stop capture.")

    # Open webcam (videoio)
    cap = cv2.VideoCapture(0)  # videoio: 0 = default camera

    if not cap.isOpened():
        print(
            "  [ERROR] Could not open webcam.\n"
            "    Make sure a camera is connected and not in use by another application."
        )
        return

    print(f"  [OK] Webcam opened -- resolution "
          f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} px, "
          f"{cap.get(cv2.CAP_PROP_FPS):.1f} fps")

    try:
        while True:
            ret, frame = cap.read()  # videoio: capture one frame
            if not ret:
                print("  [ERROR] Failed to grab frame. Stopping webcam capture.")
                break

            # Overlay instructions on the live feed
            cv2.putText(
                frame,
                "Webcam feed [videoio] -- press 'q' to quit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 255), 2,
            )

            cv2.imshow("Webcam [videoio]", frame)  # highgui: display frame

            # waitKey(1) gives ≈1 ms delay -- enough for imshow to refresh
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("  [OK] 'q' pressed -- stopping webcam capture.")
                break
    finally:
        cap.release()  # videoio: always release the capture device


# ==============================================================================
# 9. SAVING OUTPUTS -- cv2 module: imgcodecs
# ==============================================================================
def save_outputs(results: dict) -> None:
    """
    Write each processed image to the outputs/ directory.

    cv2.imwrite() -> imgcodecs module

    Parameters
    ----------
    results : dict
        Maps a descriptive filename stem to an np.ndarray.
    """
    print("\n[imgcodecs] Saving processed images to outputs/ …")
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    for name, img in results.items():
        if img is None:
            continue
        filepath = os.path.join(OUTPUTS_DIR, f"{name}.png")
        success  = cv2.imwrite(filepath, img)  # imgcodecs: encode + write
        if success:
            print(f"  [OK] Saved: {filepath}")
        else:
            print(f"  [ERROR] Failed to save: {filepath}")


# ==============================================================================
# 10. RESOURCE CLEANUP -- cv2 modules: highgui, videoio
# ==============================================================================
def cleanup() -> None:
    """
    Close all OpenCV windows.

    cv2.destroyAllWindows() -> highgui module

    Called inside a finally block in main() to guarantee execution even
    when an exception is raised.
    """
    print("\n[highgui] Closing all OpenCV windows …")
    cv2.destroyAllWindows()  # highgui


# ==============================================================================
# MAIN ENTRY POINT
# ==============================================================================
def main() -> None:
    """
    Orchestrate the full OpenCV demonstration in the following order:

    1.  File upload         (tkinter.filedialog)
    2.  Load & display      (imgcodecs, highgui)
    3.  Image properties    (core)
    4.  Image processing    (imgproc)
    5.  Feature detection   (features2d)
    6.  Face detection      (objdetect)
    7.  DNN detection       (dnn)
    8.  Webcam capture      (videoio)
    9.  Save outputs        (imgcodecs)
    10. Cleanup             (highgui, videoio)
    """
    print("=" * 60)
    print("  OpenCV Module Demonstration Application")
    print("  cv2 version:", cv2.__version__)
    print("=" * 60)

    # Ensure the outputs directory exists at start-up
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    cap = None  # Will be set inside capture_webcam; kept here for reference

    try:
        # -- Step 1 : File upload ---------------------------------------------
        print("\nStep 1 -- Select an image file …")
        image_path = select_image()
        if not image_path:
            print("No file selected. Exiting.")
            return

        # -- Step 2 : Load & display ------------------------------------------
        print("\nStep 2 -- Load & display the image …")
        image = load_and_display_image(image_path)

        # -- Step 3 : Image properties ----------------------------------------
        print("\nStep 3 -- Image properties …")
        print_image_properties(image)

        # -- Step 4 : Image processing ----------------------------------------
        print("\nStep 4 -- Image processing pipeline …")
        proc = process_image(image)
        gray    = proc["gray"]
        blurred = proc["blurred"]
        edges   = proc["edges"]

        # -- Step 5 : Feature detection ---------------------------------------
        print("\nStep 5 -- ORB feature detection …")
        kp_image = detect_features(image, gray)

        # -- Step 6 : Face detection ------------------------------------------
        print("\nStep 6 -- Haar cascade face detection …")
        face_image = detect_faces(image, gray)

        # -- Step 7 : DNN object detection ------------------------------------
        print("\nStep 7 -- DNN (MobileNet-SSD) object detection …")
        dnn_image = detect_objects_dnn(image)

        # -- Step 8 : Webcam capture ------------------------------------------
        print("\nStep 8 -- Webcam live capture …")
        capture_webcam()

        # -- Step 9 : Save outputs --------------------------------------------
        print("\nStep 9 -- Saving all outputs …")
        save_outputs(
            {
                "01_grayscale"       : gray,
                "02_blurred"         : blurred,
                "03_edges"           : edges,
                "04_orb_keypoints"   : kp_image,
                "05_face_detection"  : face_image,
                "06_dnn_detection"   : dnn_image,
            }
        )

        print("\n" + "=" * 60)
        print("  Demo complete! Check the outputs/ folder for results.")
        print("=" * 60)

    finally:
        # -- Step 10 : Cleanup ------------------------------------------------
        cleanup()


if __name__ == "__main__":
    main()

import cv2
import numpy as np
import pickle
import os
from sklearn.neighbors import KDTree

def enhance_fingerprint(image):
    """Enhance fingerprint image using various techniques"""
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Normalize
    normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(normalized, (5, 5), 0)

    # Apply adaptive thresholding
    enhanced = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    # Apply morphological operations to clean up
    kernel = np.ones((3, 3), np.uint8)
    enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel)
    enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_OPEN, kernel)

    return enhanced

def extract_minutiae(image):
    """Extract fingerprint minutiae (ridge endings and bifurcations)"""
    if image is None or np.std(image) < 1e-6:
        return []
    enhanced = enhance_fingerprint(image)

    # Apply thinning using morphological skeleton
    size = np.size(enhanced)
    skel = np.zeros(enhanced.shape, np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))

    done = False
    temp = enhanced.copy()
    while not done:
        eroded = cv2.erode(temp, element, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        opened = cv2.morphologyEx(eroded, cv2.MORPH_OPEN, element)
        subset = eroded - opened
        skel = cv2.bitwise_or(skel, subset)
        if np.array_equal(eroded, temp):
            break
        temp = eroded.copy()

        zeros = size - cv2.countNonZero(temp)
        if zeros == size:
            done = True

    # Detect minutiae using crossing number method
    minutiae = []
    h, w = skel.shape

    for i in range(1, h - 1):
        for j in range(1, w - 1):
            if skel[i, j] == 255:  # Ridge pixel
                # Calculate crossing number
                cn = 0
                neighbors = [
                    skel[i-1, j], skel[i-1, j+1], skel[i, j+1], skel[i+1, j+1],
                    skel[i+1, j], skel[i+1, j-1], skel[i, j-1], skel[i-1, j-1]
                ]

                for k in range(8):
                    cn += abs(int(neighbors[k] // 255) - int(neighbors[(k+1) % 8] // 255))

                cn = cn // 2

                # Ridge ending (cn = 1) or bifurcation (cn = 3)
                if cn == 1 or cn == 3:
                    minutiae.append({
                        'position': (j, i),
                        'type': 'ending' if cn == 1 else 'bifurcation',
                        'orientation': calculate_orientation(skel, i, j)
                    })

    return minutiae

def calculate_orientation(image, i, j, window_size=5):
    """Calculate ridge orientation at a point"""
    h, w = image.shape
    half_w = window_size // 2

    i_min = max(0, i - half_w)
    i_max = min(h, i + half_w + 1)
    j_min = max(0, j - half_w)
    j_max = min(w, j + half_w + 1)

    window = image[i_min:i_max, j_min:j_max]

    # Calculate gradient
    gx = cv2.Sobel(window, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(window, cv2.CV_64F, 0, 1, ksize=3)

    # Calculate orientation
    orientation = np.arctan2(gy.sum(), gx.sum())
    return orientation

def match_minutiae(minutiae1, minutiae2, threshold=0.7):
    """Match two sets of minutiae using spatial and orientation similarity"""
    if len(minutiae1) == 0 or len(minutiae2) == 0:
        return 0.0

    matches = 0
    tolerance_distance = 20.0  # pixels
    tolerance_angle = np.pi / 6.0  # 30 degrees

    for m_type in ('ending', 'bifurcation'):
        sub1 = [m for m in minutiae1 if m['type'] == m_type]
        sub2 = [m for m in minutiae2 if m['type'] == m_type]
        if not sub1 or not sub2:
            continue

        pts1 = np.array([m['position'] for m in sub1], dtype=np.float64)
        pts2 = np.array([m['position'] for m in sub2], dtype=np.float64)
        ang1 = np.array([m['orientation'] for m in sub1], dtype=np.float64)
        ang2 = np.array([m['orientation'] for m in sub2], dtype=np.float64)

        tree = KDTree(pts2)
        neighbors_list = tree.query_radius(pts1, r=tolerance_distance)
        for idx1, nbrs in enumerate(neighbors_list):
            if len(nbrs) == 0:
                continue
            diffs = np.abs(ang1[idx1] - ang2[nbrs])
            diffs = np.minimum(diffs, 2.0 * np.pi - diffs)
            if np.any(diffs < tolerance_angle):
                matches += 1

    # Calculate match score
    score = matches / max(len(minutiae1), len(minutiae2))
    return float(score)

def _to_gray_image(image):
    """Convert UploadedFile, bytes, or numpy array to grayscale numpy array."""
    if hasattr(image, 'read'):
        from PIL import Image
        if hasattr(image, 'seek'):
            image.seek(0)
        pil_image = Image.open(image).convert("L")
        return np.array(pil_image)

    if isinstance(image, bytes):
        nparr = np.frombuffer(image, np.uint8)
        return cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)

    if isinstance(image, np.ndarray) and len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return image

def list_enrolled_fingerprint_users(database_dir="database"):
    """Return sorted list of user IDs with enrolled fingerprint templates."""
    if not os.path.exists(database_dir):
        return []
    users = []
    for fname in os.listdir(database_dir):
        if fname.startswith("fingerprint_") and fname.endswith(".pkl"):
            users.append(fname[len("fingerprint_"):-len(".pkl")])
    return sorted(users)

def save_fingerprint_template(image, user_id="default_user"):
    """Extract and save fingerprint minutiae"""
    minutiae = extract_minutiae(image)

    os.makedirs("database", exist_ok=True)
    filepath = f"database/fingerprint_{user_id}.pkl"

    with open(filepath, 'wb') as f:
        pickle.dump(minutiae, f)

    print(f"✅ Fingerprint template saved for user: {user_id} ({len(minutiae)} minutiae)")

def load_fingerprint_template(user_id="default_user"):
    """Load fingerprint minutiae from database"""
    filepath = f"database/fingerprint_{user_id}.pkl"
    if not os.path.exists(filepath):
        return None

    with open(filepath, 'rb') as f:
        return pickle.load(f)

def verify_fingerprint(image, threshold=0.3, user_id="default_user"):
    """
    Verify fingerprint against stored template
    Returns tuple: (passed: bool, match_score: float)
    """
    # Load stored template
    stored_minutiae = load_fingerprint_template(user_id)
    if stored_minutiae is None:
        print("⚠️ No fingerprint template found. Please enroll first.")
        return False, 0.0

    image = _to_gray_image(image)
    if image is None:
        return False, 0.0

    # Extract minutiae from input
    current_minutiae = extract_minutiae(image)
    if len(current_minutiae) == 0:
        print("❌ No minutiae detected in fingerprint")
        return False, 0.0

    # Match minutiae
    score = match_minutiae(stored_minutiae, current_minutiae)
    passed = score >= threshold

    print(f"Fingerprint match score: {score:.3f} (threshold: {threshold}) - {'PASS' if passed else 'FAIL'}")

    return passed, float(score)

def identify_fingerprint(image, threshold=0.3, database_dir="database"):
    """
    Identify a fingerprint image against all enrolled fingerprint templates (1:N).
    Returns dict with detected, minutiae_count, best_user, best_score, authenticated, and candidates.
    """
    image = _to_gray_image(image)
    if image is None:
        return {
            'detected': False,
            'minutiae_count': 0,
            'best_user': None,
            'best_score': 0.0,
            'authenticated': False,
            'candidates': []
        }

    current_minutiae = extract_minutiae(image)
    if len(current_minutiae) == 0:
        return {
            'detected': False,
            'minutiae_count': 0,
            'best_user': None,
            'best_score': 0.0,
            'authenticated': False,
            'candidates': []
        }

    users = list_enrolled_fingerprint_users(database_dir)
    candidates = []
    for uid in users:
        filepath = os.path.join(database_dir, f"fingerprint_{uid}.pkl")
        with open(filepath, 'rb') as f:
            stored_minutiae = pickle.load(f)
        score = match_minutiae(stored_minutiae, current_minutiae)
        candidates.append((uid, float(score)))

    candidates.sort(key=lambda item: item[1], reverse=True)
    if not candidates:
        return {
            'detected': True,
            'minutiae_count': len(current_minutiae),
            'best_user': None,
            'best_score': 0.0,
            'authenticated': False,
            'candidates': []
        }

    best_user, best_score = candidates[0]
    return {
        'detected': True,
        'minutiae_count': len(current_minutiae),
        'best_user': best_user,
        'best_score': float(best_score),
        'authenticated': bool(best_score >= threshold),
        'candidates': candidates
    }

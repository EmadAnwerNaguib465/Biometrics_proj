import cv2
import numpy as np
from modules.face_recognition import identify_face, list_enrolled_face_users
from modules.fingerprint_recognition import identify_fingerprint, list_enrolled_fingerprint_users
from modules.settings import FACE_THRESHOLD, FINGERPRINT_THRESHOLD

# Clean confidence thresholds (passing acceptance threshold but below clean threshold => Authenticated with Error)
FACE_CLEAN_THRESHOLD = 0.90
FINGERPRINT_CLEAN_THRESHOLD = 0.70

NOISE_TYPES = ["None", "Gaussian", "Salt & Pepper", "Speckle", "Blur"]


def apply_noise(image, noise_type="None", intensity_pct=0.0, seed=42):
    """
    Apply controlled forensic noise/degradation to an image.

    Args:
        image: numpy array (grayscale HxW or BGR HxWx3, uint8)
        noise_type: One of NOISE_TYPES
        intensity_pct: Noise level from 0.0 to 100.0
        seed: Random seed for reproducible noise

    Returns:
        Noisy uint8 numpy array with the same shape as input.
    """
    if image is None or noise_type == "None" or intensity_pct <= 0:
        return None if image is None else image.copy()

    img = image.copy()
    level = float(np.clip(intensity_pct, 0.0, 100.0)) / 100.0
    rng = np.random.default_rng(seed)

    if noise_type == "Gaussian":
        sigma = level * 80.0
        noise = rng.normal(0.0, sigma, size=img.shape)
        noisy = np.clip(img.astype(np.float64) + noise, 0, 255)
        return noisy.astype(np.uint8)

    if noise_type == "Salt & Pepper":
        prob = level * 0.5
        noisy = img.copy()
        rand_matrix = rng.random(img.shape[:2])
        salt_mask = rand_matrix < (prob / 2.0)
        pepper_mask = (rand_matrix >= (prob / 2.0)) & (rand_matrix < prob)
        noisy[salt_mask] = 255
        noisy[pepper_mask] = 0
        return noisy

    if noise_type == "Speckle":
        scale = level * 0.6
        noise = rng.normal(0.0, scale, size=img.shape)
        img_float = img.astype(np.float64)
        noisy = np.clip(img_float + img_float * noise, 0, 255)
        return noisy.astype(np.uint8)

    if noise_type == "Blur":
        k = 1 + 2 * int(round(level * 10))
        if k <= 1:
            return img
        return cv2.GaussianBlur(img, (k, k), 0)

    return img


def compute_image_error(original_img, noisy_img):
    """
    Compute image degradation metrics between original and noisy images.

    Returns dict with mse, rmse, image_error_pct (normalized RMSE %), mae_pct, and psnr_db.
    """
    if original_img is None or noisy_img is None:
        return {
            'mse': 0.0,
            'rmse': 0.0,
            'image_error_pct': 0.0,
            'mae_pct': 0.0,
            'psnr_db': float('inf'),
        }

    orig = original_img.astype(np.float64)
    noisy = noisy_img.astype(np.float64)
    diff = orig - noisy
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    image_error_pct = float((rmse / 255.0) * 100.0)
    mae_pct = float((np.mean(np.abs(diff)) / 255.0) * 100.0)
    psnr_db = float(20.0 * np.log10(255.0 / rmse)) if rmse > 0 else float('inf')

    return {
        'mse': round(mse, 2),
        'rmse': round(rmse, 2),
        'image_error_pct': round(image_error_pct, 2),
        'mae_pct': round(mae_pct, 2),
        'psnr_db': round(psnr_db, 2) if np.isfinite(psnr_db) else float('inf'),
    }


def _evaluate_modality(name, clean_img, noisy_img, identify_fn, threshold, clean_threshold,
                       noise_applied, database_dir="database"):
    """Run clean + noisy 1:N identification and error calculation for one biometric modality."""
    noisy_res = identify_fn(noisy_img, threshold=threshold, database_dir=database_dir)

    if noise_applied:
        clean_res = identify_fn(clean_img, threshold=threshold, database_dir=database_dir)
    else:
        clean_res = noisy_res

    img_err = compute_image_error(clean_img, noisy_img) if noise_applied else compute_image_error(clean_img, clean_img)

    noisy_score = float(noisy_res['best_score'])
    clean_score = float(clean_res['best_score'])
    match_error_pct = round(max(0.0, (1.0 - noisy_score) * 100.0), 2)
    score_drop_pct = round(max(0.0, (clean_score - noisy_score) * 100.0), 2) if noise_applied else 0.0

    passed = bool(noisy_res['authenticated'])
    has_error = False
    error_reasons = []

    if passed:
        if noise_applied and (img_err['image_error_pct'] > 0 or score_drop_pct > 0):
            has_error = True
            error_reasons.append(
                f"{name} noise applied (Image Error: {img_err['image_error_pct']:.2f}%, Score Drop: {score_drop_pct:.2f}%)"
            )
        if noisy_score < clean_threshold:
            has_error = True
            error_reasons.append(
                f"{name} match error {match_error_pct:.2f}% (score {noisy_score:.4f} < clean threshold {clean_threshold:.2f})"
            )
        if noise_applied and clean_res['best_user'] != noisy_res['best_user']:
            has_error = True
            error_reasons.append(
                f"{name} identity shifted from {clean_res['best_user']} to {noisy_res['best_user']} due to noise"
            )
    else:
        if not noisy_res['detected']:
            error_reasons.append(f"No {name.lower()} features detected")
        else:
            error_reasons.append(
                f"{name} score {noisy_score:.4f} below threshold {threshold:.2f} (Match Error: {match_error_pct:.2f}%)"
            )

    return {
        'modality': name,
        'detected': noisy_res['detected'],
        'best_user': noisy_res['best_user'],
        'best_score': round(noisy_score, 4),
        'clean_best_user': clean_res['best_user'],
        'clean_score': round(clean_score, 4),
        'threshold': threshold,
        'clean_threshold': clean_threshold,
        'authenticated': passed,
        'authenticated_with_error': passed and has_error,
        'match_error_pct': match_error_pct,
        'score_drop_pct': score_drop_pct,
        'image_error': img_err,
        'candidates': noisy_res['candidates'],
        'error_reasons': error_reasons,
        'identity_flipped': bool(noise_applied and clean_res['best_user'] != noisy_res['best_user']),
    }


def analyze_forensic_biometrics(
    face_bgr=None,
    fingerprint_gray=None,
    noise_type="None",
    noise_intensity_pct=0.0,
    apply_to_face=True,
    apply_to_fingerprint=True,
    face_threshold=FACE_THRESHOLD,
    fingerprint_threshold=FINGERPRINT_THRESHOLD,
    database_dir="database",
    seed=42,
):
    """
    Perform 1:N forensic biometric identification, optional noise injection,
    and authentication + error analysis.
    """
    noise_active = (noise_type != "None" and noise_intensity_pct > 0)

    face_noisy = None
    fp_noisy = None
    face_report = None
    fp_report = None

    if face_bgr is not None:
        face_noise_applied = noise_active and apply_to_face
        face_noisy = apply_noise(face_bgr, noise_type, noise_intensity_pct, seed=seed) if face_noise_applied else face_bgr.copy()
        face_report = _evaluate_modality(
            "Face",
            face_bgr,
            face_noisy,
            identify_face,
            face_threshold,
            FACE_CLEAN_THRESHOLD,
            face_noise_applied,
            database_dir=database_dir,
        )

    if fingerprint_gray is not None:
        fp_noise_applied = noise_active and apply_to_fingerprint
        fp_noisy = apply_noise(fingerprint_gray, noise_type, noise_intensity_pct, seed=seed) if fp_noise_applied else fingerprint_gray.copy()
        fp_report = _evaluate_modality(
            "Fingerprint",
            fingerprint_gray,
            fp_noisy,
            identify_fingerprint,
            fingerprint_threshold,
            FINGERPRINT_CLEAN_THRESHOLD,
            fp_noise_applied,
            database_dir=database_dir,
        )

    # Combine modalities to determine overall person identity and auth status
    modalities = [r for r in (face_report, fp_report) if r is not None]
    if not modalities:
        return {
            'identified_user': None,
            'authenticated': False,
            'authenticated_with_error': False,
            'status': 'No Input',
            'overall_error_pct': 100.0,
            'overall_image_error_pct': 0.0,
            'overall_score_drop_pct': 0.0,
            'face': None,
            'fingerprint': None,
            'face_noisy_img': None,
            'fingerprint_noisy_img': None,
            'combined_candidates': [],
            'reasons': ['No biometric image provided.'],
        }

    # Build combined candidate scores across all enrolled users
    all_users = sorted(set(list_enrolled_face_users(database_dir) + list_enrolled_fingerprint_users(database_dir)))
    face_scores = dict(face_report['candidates']) if face_report else {}
    fp_scores = dict(fp_report['candidates']) if fp_report else {}

    combined_candidates = []
    for uid in all_users:
        parts = []
        if face_report is not None:
            parts.append(face_scores.get(uid, 0.0))
        if fp_report is not None:
            parts.append(fp_scores.get(uid, 0.0))
        avg_score = float(np.mean(parts)) if parts else 0.0
        combined_candidates.append({
            'user_id': uid,
            'face_score': round(face_scores.get(uid, 0.0), 4) if face_report else None,
            'fingerprint_score': round(fp_scores.get(uid, 0.0), 4) if fp_report else None,
            'combined_score': round(avg_score, 4),
            'error_pct': round(max(0.0, (1.0 - avg_score) * 100.0), 2),
        })
    combined_candidates.sort(key=lambda item: item['combined_score'], reverse=True)

    # Determine overall identity & authentication status
    reasons = []
    for r in modalities:
        reasons.extend(r['error_reasons'])

    if len(modalities) == 1:
        r = modalities[0]
        authenticated = r['authenticated']
        authenticated_with_error = r['authenticated_with_error']
        identified_user = r['best_user'] if authenticated else None
        overall_match_error = r['match_error_pct']
        overall_img_error = r['image_error']['image_error_pct']
        overall_drop = r['score_drop_pct']
    else:
        face_ok = face_report['authenticated']
        fp_ok = fp_report['authenticated']
        face_user = face_report['best_user']
        fp_user = fp_report['best_user']

        if face_ok and fp_ok:
            if face_user == fp_user:
                authenticated = True
                authenticated_with_error = face_report['authenticated_with_error'] or fp_report['authenticated_with_error']
                identified_user = face_user
            else:
                authenticated = False
                authenticated_with_error = False
                identified_user = combined_candidates[0]['user_id'] if combined_candidates else None
                reasons.append(
                    f"Identity conflict: Face matched '{face_user}' while Fingerprint matched '{fp_user}'"
                )
        elif face_ok or fp_ok:
            # One modality passed and the other failed -> Authenticated with Error
            authenticated = True
            authenticated_with_error = True
            identified_user = face_user if face_ok else fp_user
            passed_name = "Face" if face_ok else "Fingerprint"
            failed_name = "Fingerprint" if face_ok else "Face"
            reasons.append(f"Partial authentication: {passed_name} passed for '{identified_user}', but {failed_name} failed")
        else:
            authenticated = False
            authenticated_with_error = False
            identified_user = None

        overall_match_error = round(float(np.mean([r['match_error_pct'] for r in modalities])), 2)
        img_errors = [r['image_error']['image_error_pct'] for r in modalities if r['image_error']['image_error_pct'] > 0]
        overall_img_error = round(float(np.mean(img_errors)), 2) if img_errors else 0.0
        drops = [r['score_drop_pct'] for r in modalities if r['score_drop_pct'] > 0]
        overall_drop = round(float(np.mean(drops)), 2) if drops else 0.0

    if not authenticated:
        status = "Not Authenticated"
    elif authenticated_with_error:
        status = "Authenticated with Error"
    else:
        status = "Authenticated"

    return {
        'identified_user': identified_user,
        'closest_candidate': combined_candidates[0]['user_id'] if combined_candidates else None,
        'authenticated': authenticated,
        'authenticated_with_error': authenticated_with_error,
        'status': status,
        'overall_error_pct': overall_match_error,
        'overall_image_error_pct': overall_img_error,
        'overall_score_drop_pct': overall_drop,
        'face': face_report,
        'fingerprint': fp_report,
        'face_noisy_img': face_noisy,
        'fingerprint_noisy_img': fp_noisy,
        'combined_candidates': combined_candidates,
        'reasons': reasons,
    }

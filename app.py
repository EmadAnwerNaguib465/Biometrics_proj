import streamlit as st
import cv2
import numpy as np
from PIL import Image
from modules.authentication import authenticate_user
from modules.utils import verify_password
from modules.liveness_detection import check_liveness
from modules.face_recognition import save_face_embedding, extract_face_embedding, list_enrolled_face_users
from modules.fingerprint_recognition import save_fingerprint_template, list_enrolled_fingerprint_users
from modules.forensic_analysis import analyze_forensic_biometrics, apply_noise, NOISE_TYPES
from modules.settings import FACE_THRESHOLD, FINGERPRINT_THRESHOLD
import os

IMAGE_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]

# Page configuration
st.set_page_config(
    page_title="Forensic Biometric Analysis & Authentication",
    page_icon="🔐",
    layout="wide"
)

# Initialize session state
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'enrollment_mode' not in st.session_state:
    st.session_state.enrollment_mode = False
if 'user_id' not in st.session_state:
    st.session_state.user_id = "default_user"
if 'last_result' not in st.session_state:
    st.session_state.last_result = None

# Title and description
st.title("🔐 Multi-Modal Biometric Authentication System")
st.markdown("### Secure access using face recognition, fingerprint matching, and liveness detection")

# Sidebar for mode selection
with st.sidebar:
    st.header("⚙️ Settings")
    mode = st.radio(
        "Select Mode",
        ["Authentication", "Enrollment"],
        index=0 if not st.session_state.enrollment_mode else 1
    )
    st.session_state.enrollment_mode = (mode == "Enrollment")

    st.divider()

    if st.session_state.enrollment_mode:
        user_id = st.text_input("User ID (for new enrollment)", value=st.session_state.user_id)
        st.session_state.user_id = user_id
        st.divider()

    face_users = list_enrolled_face_users()
    fp_users = list_enrolled_fingerprint_users()
    all_enrolled = sorted(set(face_users + fp_users))
    st.markdown("### 👥 Enrolled Users")
    if all_enrolled:
        for u in all_enrolled:
            has_f = "👤" if u in face_users else ""
            has_fp = "👆" if u in fp_users else ""
            st.caption(f"- **{u}** {has_f} {has_fp}")
    else:
        st.caption("No enrolled users yet.")

    st.divider()

    st.markdown("### 📊 System Info")
    st.info("""
    **Forensic & Auth Modes:**
    - 1:N Forensic Identification & Noise Error
    - Face + Fingerprint (biometric)
    - Password (fallback)
    """)

# Main content area
if st.session_state.enrollment_mode:
    # ===== ENROLLMENT MODE =====
    st.header("📝 Enrollment Mode")
    st.info("Register your biometric data for authentication")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("👤 Face Enrollment")
        face_src = st.radio("Face Input", ["Upload Image", "Camera"], horizontal=True, key="face_enroll_src")
        if face_src == "Upload Image":
            face_enroll = st.file_uploader("Upload face image", type=IMAGE_TYPES, key="face_enroll_file")
        else:
            face_enroll = st.camera_input("Capture your face")

        if face_enroll and st.button("💾 Save Face Template", key="save_face"):
            with st.spinner("Processing face..."):
                try:
                    image = Image.open(face_enroll).convert("RGB")
                    img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

                    embedding = extract_face_embedding(img_bgr)
                    if embedding is not None:
                        save_face_embedding(embedding, st.session_state.user_id)
                        st.success(f"✅ Face template saved for user: {st.session_state.user_id}")
                    else:
                        st.error("❌ Could not detect face in image")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

    with col2:
        st.subheader("👆 Fingerprint Enrollment")
        fingerprint_enroll = st.file_uploader(
            "Upload fingerprint image",
            type=IMAGE_TYPES,
            key="fingerprint_enroll"
        )

        if fingerprint_enroll and st.button("💾 Save Fingerprint Template", key="save_fingerprint"):
            with st.spinner("Processing fingerprint..."):
                try:
                    image = Image.open(fingerprint_enroll).convert("L")
                    img_gray = np.array(image)

                    save_fingerprint_template(img_gray, st.session_state.user_id)
                    st.success(f"✅ Fingerprint template saved for user: {st.session_state.user_id}")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

else:
    # ===== AUTHENTICATION MODE =====
    st.header("🔓 Forensic Analysis & Authentication")

    # Create tabs for different input methods
    tab_forensic, tab1, tab2, tab3 = st.tabs([
        "🔍 Forensic Identification & Noise",
        "📸 Biometric Login",
        "🔑 Password Login",
        "🔒 Multi-Factor"
    ])

    with tab_forensic:
        st.subheader("🔍 Identify Person, Authenticate & Analyze Noise Error")
        st.caption("Upload a face and/or fingerprint image to identify who the person is, verify authentication (including whether authenticated with error), and measure noise impact.")

        f_col1, f_col2 = st.columns(2)
        with f_col1:
            forensic_face_src = st.radio("Face Source", ["Upload Image", "Camera"], horizontal=True, key="forensic_face_src")
            if forensic_face_src == "Upload Image":
                forensic_face_file = st.file_uploader("👤 Upload Face Image", type=IMAGE_TYPES, key="forensic_face_file")
            else:
                forensic_face_file = st.camera_input("📸 Capture Face", key="forensic_face_cam")

        with f_col2:
            forensic_fp_file = st.file_uploader("👆 Upload Fingerprint Image", type=IMAGE_TYPES, key="forensic_fp_file")

        st.markdown("#### 🎛️ Noise & Forensic Options")
        n_col1, n_col2, n_col3 = st.columns([2, 2, 2])
        with n_col1:
            noise_type = st.selectbox("Apply Noise Type", NOISE_TYPES, index=0, key="forensic_noise_type")
        with n_col2:
            noise_intensity = st.slider(
                "Noise Intensity (%)",
                min_value=0,
                max_value=100,
                value=0 if noise_type == "None" else 20,
                disabled=(noise_type == "None"),
                key="forensic_noise_intensity"
            )
        with n_col3:
            apply_to_face = st.checkbox("Apply Noise to Face", value=True, key="apply_noise_face")
            apply_to_fp = st.checkbox("Apply Noise to Fingerprint", value=True, key="apply_noise_fp")
            enable_forensic_liveness = st.checkbox("Run Face Liveness Check", value=False, key="forensic_liveness")

        face_bgr_clean = None
        if forensic_face_file is not None:
            forensic_face_file.seek(0)
            face_rgb = np.array(Image.open(forensic_face_file).convert("RGB"))
            face_bgr_clean = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR)

        fp_gray_clean = None
        if forensic_fp_file is not None:
            forensic_fp_file.seek(0)
            fp_gray_clean = np.array(Image.open(forensic_fp_file).convert("L"))

        noise_active = (noise_type != "None" and noise_intensity > 0)
        if face_bgr_clean is not None or fp_gray_clean is not None:
            st.markdown("#### 🖼️ Image Preview (Original vs. Noisy)")
            prev_cols = st.columns(2)
            if face_bgr_clean is not None:
                with prev_cols[0]:
                    face_preview_noisy = apply_noise(face_bgr_clean, noise_type, noise_intensity) if (noise_active and apply_to_face) else face_bgr_clean
                    c1, c2 = st.columns(2)
                    c1.image(cv2.cvtColor(face_bgr_clean, cv2.COLOR_BGR2RGB), caption="Original Face", use_column_width=True)
                    c2.image(
                        cv2.cvtColor(face_preview_noisy, cv2.COLOR_BGR2RGB),
                        caption=f"Noisy Face ({noise_type} {noise_intensity}%)" if (noise_active and apply_to_face) else "Face (No Noise)",
                        use_column_width=True
                    )
            if fp_gray_clean is not None:
                with prev_cols[1]:
                    fp_preview_noisy = apply_noise(fp_gray_clean, noise_type, noise_intensity) if (noise_active and apply_to_fp) else fp_gray_clean
                    c1, c2 = st.columns(2)
                    c1.image(fp_gray_clean, caption="Original Fingerprint", use_column_width=True)
                    c2.image(
                        fp_preview_noisy,
                        caption=f"Noisy Fingerprint ({noise_type} {noise_intensity}%)" if (noise_active and apply_to_fp) else "Fingerprint (No Noise)",
                        use_column_width=True
                    )

        if st.button("🚀 Analyze & Identify", key="run_forensic", type="primary"):
            if face_bgr_clean is None and fp_gray_clean is None:
                st.warning("⚠️ Please upload a face and/or fingerprint image first.")
            else:
                with st.spinner("Running 1:N identification and forensic error analysis..."):
                    if enable_forensic_liveness and face_bgr_clean is not None:
                        face_for_live = apply_noise(face_bgr_clean, noise_type, noise_intensity) if (noise_active and apply_to_face) else face_bgr_clean
                        is_live = check_liveness(face_for_live)
                        if not is_live:
                            st.error("🚨 Liveness check failed! Face appears to be spoofed.")
                            st.stop()

                    report = analyze_forensic_biometrics(
                        face_bgr=face_bgr_clean,
                        fingerprint_gray=fp_gray_clean,
                        noise_type=noise_type,
                        noise_intensity_pct=float(noise_intensity),
                        apply_to_face=apply_to_face,
                        apply_to_fingerprint=apply_to_fp,
                        face_threshold=FACE_THRESHOLD,
                        fingerprint_threshold=FINGERPRINT_THRESHOLD,
                    )

                    st.divider()
                    st.markdown("### 📋 Forensic Analysis Result")

                    person_label = report['identified_user'] if report['identified_user'] else f"Unknown (Closest: {report['closest_candidate'] or 'N/A'})"

                    if report['status'] == "Authenticated":
                        st.success(f"✅ **Status: Authenticated (No Significant Error)** — Identified Person: **{person_label}**")
                    elif report['status'] == "Authenticated with Error":
                        st.warning(f"⚠️ **Status: Authenticated with Error** — Identified Person: **{person_label}**")
                    else:
                        st.error(f"❌ **Status: Not Authenticated** — Person: **{person_label}**")

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Identified Person", report['identified_user'] or "Unknown")
                    m2.metric("Biometric Match Error", f"{report['overall_error_pct']:.2f}%")
                    m3.metric("Image Noise Error (NRMSE)", f"{report['overall_image_error_pct']:.2f}%")
                    m4.metric("Noise Score Drop", f"{report['overall_score_drop_pct']:.2f}%")

                    # Per-modality detailed metrics
                    mod_cols = st.columns(2)
                    if report['face'] is not None:
                        fr = report['face']
                        with mod_cols[0]:
                            st.markdown("#### 👤 Face Analysis")
                            st.write(f"- **Best Match:** `{fr['best_user']}` (Clean: `{fr['clean_best_user']}`)")
                            st.write(f"- **Score:** `{fr['best_score']:.4f}` (Clean: `{fr['clean_score']:.4f}`, Threshold: `{fr['threshold']:.2f}`)")
                            st.write(f"- **Authenticated:** {'Yes' if fr['authenticated'] else 'No'} | **With Error:** {'Yes' if fr['authenticated_with_error'] else 'No'}")
                            st.write(f"- **Match Error %:** `{fr['match_error_pct']:.2f}%` | **Score Drop %:** `{fr['score_drop_pct']:.2f}%`")
                            if fr['image_error']['image_error_pct'] > 0:
                                psnr_txt = f"{fr['image_error']['psnr_db']} dB" if np.isfinite(fr['image_error']['psnr_db']) else "∞"
                                st.write(f"- **Image Error:** `{fr['image_error']['image_error_pct']:.2f}%` (MSE: `{fr['image_error']['mse']}`, PSNR: `{psnr_txt}`)")

                    if report['fingerprint'] is not None:
                        fpr = report['fingerprint']
                        with mod_cols[1]:
                            st.markdown("#### 👆 Fingerprint Analysis")
                            st.write(f"- **Best Match:** `{fpr['best_user']}` (Clean: `{fpr['clean_best_user']}`)")
                            st.write(f"- **Score:** `{fpr['best_score']:.4f}` (Clean: `{fpr['clean_score']:.4f}`, Threshold: `{fpr['threshold']:.2f}`)")
                            st.write(f"- **Authenticated:** {'Yes' if fpr['authenticated'] else 'No'} | **With Error:** {'Yes' if fpr['authenticated_with_error'] else 'No'}")
                            st.write(f"- **Match Error %:** `{fpr['match_error_pct']:.2f}%` | **Score Drop %:** `{fpr['score_drop_pct']:.2f}%`")
                            if fpr['image_error']['image_error_pct'] > 0:
                                psnr_txt = f"{fpr['image_error']['psnr_db']} dB" if np.isfinite(fpr['image_error']['psnr_db']) else "∞"
                                st.write(f"- **Image Error:** `{fpr['image_error']['image_error_pct']:.2f}%` (MSE: `{fpr['image_error']['mse']}`, PSNR: `{psnr_txt}`)")

                    if report['reasons']:
                        st.markdown("#### 🔎 Error & Decision Details")
                        for reason in report['reasons']:
                            st.write(f"- {reason}")

                    if report['combined_candidates']:
                        with st.expander("🏆 All Enrolled Candidates Ranking"):
                            st.dataframe(report['combined_candidates'], use_container_width=True)

    with tab1:
        st.subheader("Biometric Identification & Login (No User ID Needed)")

        col1, col2 = st.columns(2)

        with col1:
            bio_face_src = st.radio("Face Source", ["Upload Image", "Camera"], horizontal=True, key="bio_face_src")
            if bio_face_src == "Upload Image":
                face_img = st.file_uploader("👤 Upload Face Image", type=IMAGE_TYPES, key="bio_face_file")
            else:
                face_img = st.camera_input("📸 Capture Face", key="bio_face_cam")

        with col2:
            fingerprint_img = st.file_uploader(
                "👆 Upload Fingerprint",
                type=IMAGE_TYPES,
                key="bio_fp_file"
            )

        run_bio_liveness = st.checkbox("Run Face Liveness Check", value=False, key="bio_liveness")

        if st.button("🚀 Identify & Authenticate", key="auth_bio"):
            if not face_img and not fingerprint_img:
                st.warning("⚠️ Please provide at least one biometric input")
            else:
                with st.spinner("Identifying person across database..."):
                    face_bgr_bio = None
                    if face_img:
                        face_img.seek(0)
                        image = Image.open(face_img).convert("RGB")
                        face_bgr_bio = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

                        if run_bio_liveness:
                            is_live = check_liveness(face_bgr_bio)
                            if not is_live:
                                st.error("🚨 Liveness check failed! Face appears to be spoofed.")
                                st.stop()
                            else:
                                st.success("✅ Liveness check passed")

                    fp_gray_bio = None
                    if fingerprint_img:
                        fingerprint_img.seek(0)
                        fp_gray_bio = np.array(Image.open(fingerprint_img).convert("L"))

                    report = analyze_forensic_biometrics(
                        face_bgr=face_bgr_bio,
                        fingerprint_gray=fp_gray_bio,
                        noise_type="None",
                        noise_intensity_pct=0.0,
                        face_threshold=FACE_THRESHOLD,
                        fingerprint_threshold=FINGERPRINT_THRESHOLD,
                    )

                    scores = {}
                    if report['face'] is not None:
                        scores['face_similarity'] = report['face']['best_score']
                    if report['fingerprint'] is not None:
                        scores['fingerprint_match'] = report['fingerprint']['best_score']

                    st.session_state.last_result = {
                        'authenticated': report['authenticated'],
                        'identified_user': report['identified_user'],
                        'status': report['status'],
                        'error_pct': report['overall_error_pct'],
                        'scores': scores,
                    }

                    if report['status'] == "Authenticated":
                        st.success(f"✅ Authenticated! Identified Person: **{report['identified_user']}**")
                        st.balloons()
                        st.session_state.authenticated = True
                    elif report['status'] == "Authenticated with Error":
                        st.warning(f"⚠️ Authenticated with Error! Identified Person: **{report['identified_user']}** (Match Error: {report['overall_error_pct']:.2f}%)")
                        st.session_state.authenticated = True
                    else:
                        closest = report['closest_candidate'] or "None"
                        st.error(f"❌ Not Authenticated (Unknown Person — Closest candidate: **{closest}**)")

                    if scores:
                        st.markdown("### 📊 Biometric Scores")
                        score_cols = st.columns(len(scores))
                        for idx, (score_type, score_value) in enumerate(scores.items()):
                            with score_cols[idx]:
                                if 'face' in score_type:
                                    st.metric("Face Similarity", f"{score_value:.4f}", delta=f"Error: {(1-score_value)*100:.1f}%")
                                elif 'fingerprint' in score_type:
                                    st.metric("Fingerprint Match", f"{score_value:.4f}", delta=f"Error: {(1-score_value)*100:.1f}%")

                    with st.expander("📋 Full Identification Details"):
                        st.json(report)

    with tab2:
        st.subheader("Password Fallback")
        password = st.text_input("🔑 Enter Password", type="password", key="pwd_only")

        if st.button("🚀 Login with Password", key="auth_pwd"):
            if not password:
                st.warning("⚠️ Please enter a password")
            else:
                with st.spinner("Verifying..."):
                    result = authenticate_user(
                        None,
                        None,
                        password,
                        user_id=st.session_state.user_id,
                        require_biometric=False
                    )

                    st.session_state.last_result = result

                    if result['authenticated']:
                        st.success("✅ Authentication Successful!")
                        st.session_state.authenticated = True
                    else:
                        st.error("❌ Authentication Failed")

    with tab3:
        st.subheader("Multi-Factor Authentication (No User ID Needed)")
        st.info("All provided factors must pass; biometrics are automatically identified across enrolled users.")

        col1, col2 = st.columns(2)

        with col1:
            mfa_face_src = st.radio("Face Source", ["Upload Image", "Camera"], horizontal=True, key="mfa_face_src")
            if mfa_face_src == "Upload Image":
                face_mfa = st.file_uploader("👤 Upload Face Image", type=IMAGE_TYPES, key="face_mfa_file")
            else:
                face_mfa = st.camera_input("📸 Capture Face", key="face_mfa")

        with col2:
            fingerprint_mfa = st.file_uploader(
                "👆 Upload Fingerprint",
                type=IMAGE_TYPES,
                key="fp_mfa"
            )

        password_mfa = st.text_input("🔑 Enter Password", type="password", key="pwd_mfa")
        run_mfa_liveness = st.checkbox("Run Face Liveness Check", value=False, key="mfa_liveness")

        if st.button("🚀 Identify & Authenticate (All Factors)", key="auth_mfa"):
            if not (face_mfa or fingerprint_mfa or password_mfa):
                st.warning("⚠️ Please provide at least one authentication factor")
            else:
                with st.spinner("Identifying and verifying all factors..."):
                    face_bgr_mfa = None
                    if face_mfa:
                        face_mfa.seek(0)
                        face_bgr_mfa = cv2.cvtColor(np.array(Image.open(face_mfa).convert("RGB")), cv2.COLOR_RGB2BGR)
                        if run_mfa_liveness and not check_liveness(face_bgr_mfa):
                            st.error("🚨 Liveness check failed!")
                            st.stop()

                    fp_gray_mfa = None
                    if fingerprint_mfa:
                        fingerprint_mfa.seek(0)
                        fp_gray_mfa = np.array(Image.open(fingerprint_mfa).convert("L"))

                    bio_report = None
                    if face_bgr_mfa is not None or fp_gray_mfa is not None:
                        bio_report = analyze_forensic_biometrics(
                            face_bgr=face_bgr_mfa,
                            fingerprint_gray=fp_gray_mfa,
                            noise_type="None",
                            noise_intensity_pct=0.0,
                            face_threshold=FACE_THRESHOLD,
                            fingerprint_threshold=FINGERPRINT_THRESHOLD,
                        )

                    factors_ok = True
                    if bio_report is not None:
                        if bio_report['face'] is not None and not bio_report['face']['authenticated']:
                            factors_ok = False
                        if bio_report['fingerprint'] is not None and not bio_report['fingerprint']['authenticated']:
                            factors_ok = False
                        if (bio_report['face'] is not None and bio_report['fingerprint'] is not None
                                and bio_report['face']['best_user'] != bio_report['fingerprint']['best_user']):
                            factors_ok = False
                    if password_mfa and not verify_password(password_mfa):
                        factors_ok = False

                    scores = {}
                    if bio_report and bio_report['face'] is not None:
                        scores['face_similarity'] = bio_report['face']['best_score']
                    if bio_report and bio_report['fingerprint'] is not None:
                        scores['fingerprint_match'] = bio_report['fingerprint']['best_score']

                    identified = bio_report['identified_user'] if bio_report else None
                    st.session_state.last_result = {
                        'authenticated': factors_ok,
                        'identified_user': identified,
                        'scores': scores,
                    }

                    if factors_ok:
                        label = f" — Identified Person: **{identified}**" if identified else ""
                        st.success(f"✅ Multi-Factor Authentication Successful!{label}")
                        st.balloons()
                        st.session_state.authenticated = True
                    else:
                        st.error("❌ Multi-Factor Authentication Failed")

                    if scores:
                        st.markdown("### 📊 Biometric Scores")
                        score_cols = st.columns(len(scores))
                        for idx, (score_type, score_value) in enumerate(scores.items()):
                            with score_cols[idx]:
                                if 'face' in score_type:
                                    st.metric("Face Similarity", f"{score_value:.4f}")
                                elif 'fingerprint' in score_type:
                                    st.metric("Fingerprint Match", f"{score_value:.4f}")

                    if bio_report is not None:
                        with st.expander("📋 Full Identification Details"):
                            st.json(bio_report)

# Show authenticated state
if st.session_state.authenticated:
    st.success("🎉 You are currently authenticated!")

    # Show last authentication scores if available
    if st.session_state.last_result and 'scores' in st.session_state.last_result:
        with st.expander("📊 View Last Authentication Scores"):
            scores = st.session_state.last_result['scores']
            for score_name, score_value in scores.items():
                st.write(f"**{score_name.replace('_', ' ').title()}:** {score_value:.4f}")

    if st.button("🚪 Logout"):
        st.session_state.authenticated = False
        st.session_state.last_result = None
        st.rerun()

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: gray;'>
    🔐 Multi-Modal Biometric Authentication System v1.1<br>
    Secure • Fast • Reliable • Score-Based Verification
</div>
""", unsafe_allow_html=True)

"""
Photoblurpyt - Real-time Peace Sign Hand Gesture Detection
Opencv + MediaPipe: mendeteksi gestur "peace sign" dari webcam
dan mengaktifkan blur effect saat gestur terdeteksi.

Tekan 'q' untuk keluar.
"""

import cv2
import mediapipe as mp


def is_finger_extended(landmarks, finger_tip_id, finger_pip_id, hand_label, frame_height=None):
    """Mengecek apakah jari dalam posisi extended (terangkat) berdasarkan landmark MediaPipe.
    
    Logika:
    - Posisi jari extended: ujung jari (tip) LEBIH ATAS dari sendi PIP (Proximal Interphalangeal).
    - MediaPipe y-axis: y lebih kecil = lebih atas (origin di top-left gambar).
    """
    tip = landmarks.landmark[finger_tip_id]
    pip = landmarks.landmark[finger_pip_id]
    
    return tip.y < pip.y  # tip lebih atas dari pip


def detect_peace_sign(landmarks, hand_label):
    """Mendeteksi gestur peace sign dari landmark tangan.
    
    Peace sign:
    - Jari telunjuk (INDEX_FINGER_TIP=8, PIP=6) EXTENDED
    - Jari tengah (MIDDLE_FINGER_TIP=12, PIP=10) EXTENDED
    - Jari manis (RING_FINGER_TIP=16, PIP=14) FOLDED
    - Jari kelingking (PINKY_TIP=20, PIP=18) FOLDED
    - Jempol (THUMB_TIP=4, IP=2) FOLDED
    """
    # Daftar landmark sesuai MediaPipe hand model
    INDEX_TIP, INDEX_PIP = 8, 6
    MIDDLE_TIP, MIDDLE_PIP = 12, 10
    RING_TIP, RING_PIP = 16, 14
    PINKY_TIP, PINKY_PIP = 20, 18
    THUMB_TIP, THUMB_IP = 4, 2
    
    # Jari telunjuk & tengah harus extended (terangkat)
    index_extended = is_finger_extended(landmarks, INDEX_TIP, INDEX_PIP, hand_label)
    middle_extended = is_finger_extended(landmarks, MIDDLE_TIP, MIDDLE_PIP, hand_label)
    
    # Jari manis & kelingking harus terlipat (FOLDED = tip.y > pip.y)
    ring_folded = landmarks.landmark[RING_TIP].y > landmarks.landmark[RING_PIP].y
    pinky_folded = landmarks.landmark[PINKY_TIP].y > landmarks.landmark[PINKY_PIP].y
    
    # Jempol terlipat: tip lebih bawah dari IP
    thumb_folded = landmarks.landmark[THUMB_TIP].y > landmarks.landmark[THUMB_IP].y
    
    return index_extended and middle_extended and ring_folded and pinky_folded and thumb_folded


def main():
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5
    )
    
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    if not cap.isOpened():
        print("ERROR: Gagal membuka webcam")
        return
    
    print("Photoblurpyt berjalan. Tekan 'q' untuk keluar.")
    print("-- Brilian Biz --")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            continue
        
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        
        peace_detected = False
        
        try:
            if results.multi_hand_landmarks:
                for hand_landmarks, handedness in zip(
                    results.multi_hand_landmarks,
                    results.multi_handedness
                ):
                    label = handedness.classification[0].label
                    # Koordinat normalized -> pixel coords
                    h, w, _ = frame.shape
                    landmarks_pixel = [
                        (int(lm.x * w), int(lm.y * h))
                        for lm in hand_landmarks.landmark
                    ]
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )
                    
                    if detect_peace_sign(hand_landmarks, label):
                        peace_detected = True
        except Exception as e:
            pass
        
        if peace_detected:
            blur_kernel = (21, 21)
            frame = cv2.GaussianBlur(frame, blur_kernel, 0)
            cv2.putText(frame, "Peace Detected: BLUR ON", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        else:
            cv2.putText(frame, "Normal", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        cv2.imshow("Photoblurpyt", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

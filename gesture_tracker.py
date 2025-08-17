import cv2
import mediapipe as mp
import numpy as np
import math
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# --- Constants for Optimization and Control ---
# Lower resolution means faster processing
CAM_WIDTH = 1280
CAM_HEIGHT = 720
# Hand distance range for volume mapping (found by testing)
VOL_MIN_DIST = 20
VOL_MAX_DIST = 200

def main():
    """
    Main function to run the gesture volume control application.
    """
    # --- Webcam and MediaPipe Setup ---
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera.")
        return
        
    cap.set(3, CAM_WIDTH)
    cap.set(4, CAM_HEIGHT)

    # Initialize MediaPipe Hands with performance optimizations
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,  # Only track one hand
        min_detection_confidence=0.9,
        min_tracking_confidence=0.7                             
    )
    mp_drawing = mp.solutions.drawing_utils

    # --- Windows Audio Setup ---
    try:
        devices = AudioUtilities.GetSpeakers()
        interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        volume = cast(interface, POINTER(IAudioEndpointVolume))
        vol_range = volume.GetVolumeRange()
        min_vol, max_vol = vol_range[0], vol_range[1]
    except Exception as e:
        print(f"Error initializing audio control: {e}")
        print("Please ensure you are on Windows and have pycaw installed.")
        cap.release()
        return

    # --- Main Loop ---
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        # Flip the frame for a selfie-view and convert BGR to RGB
        frame = cv2.cvtColor(cv2.flip(frame, 3), cv2.COLOR_BGR2RGB)
        # To improve performance, optionally mark the image as not writeable
        frame.flags.writeable = False
        results = hands.process(frame)
        frame.flags.writeable = True

        # Convert the color back to BGR for rendering
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        if results.multi_hand_landmarks:
            # Process the single detected hand
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # Get coordinates for thumb and index finger
            thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            
            h, w, _ = frame.shape
            thumb_x, thumb_y = int(thumb_tip.x * w), int(thumb_tip.y * h)
            index_x, index_y = int(index_tip.x * w), int(index_tip.y * h)

            # Calculate the distance between thumb and index finger
            length = math.hypot(index_x - thumb_x, index_y - thumb_y)

            # Map the hand distance to the system volume range
            vol_level = np.interp(length, [VOL_MIN_DIST, VOL_MAX_DIST], [min_vol, max_vol])
            volume.SetMasterVolumeLevel(vol_level, None)

            # --- Visual Feedback ---
            # Draw circles on tips and line between them
            cv2.circle(frame, (thumb_x, thumb_y), 10, (255, 0, 255), cv2.FILLED)
            cv2.circle(frame, (index_x, index_y), 10, (255, 0, 255), cv2.FILLED)
            cv2.line(frame, (thumb_x, thumb_y), (index_x, index_y), (255, 0, 255), 3)

            # Draw a volume bar
            vol_percent = np.interp(length, [VOL_MIN_DIST, VOL_MAX_DIST], [0, 100])
            cv2.rectangle(frame, (50, 150), (85, 400), (0, 255, 0), 3)
            bar_height = int(np.interp(vol_percent, [0, 100], [400, 150]))
            cv2.rectangle(frame, (50, bar_height), (85, 400), (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, f'{int(vol_percent)} %', (40, 450), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 3)

        cv2.imshow('Gesture Volume Control', frame)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    # --- Cleanup ---
    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    main()
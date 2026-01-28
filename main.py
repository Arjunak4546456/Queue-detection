import cv2
import time
import sys

def main():
    print("--- Robust Head Counting System ---")
    
    # 1. Load Haar Cascades (Face Detectors)
    frontal_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    profile_path = cv2.data.haarcascades + 'haarcascade_profileface.xml'
    
    face_cascade = cv2.CascadeClassifier(frontal_path)
    profile_cascade = cv2.CascadeClassifier(profile_path)
    
    if face_cascade.empty():
        print("Error: Could not load frontal face cascade.")
        return

    # 2. Find and Initialize Camera
    cap = None
    working_index = -1
    
    # Try indices 0, 1, 2
    for i in range(3):
        print(f"Attempting to open camera at index {i}...")
        # CAP_DSHOW is generally more stable on Windows
        temp_cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        
        if temp_cap.isOpened():
            # Give the camera a moment to warm up
            time.sleep(1.0) 
            
            # Read a test frame
            ret, frame = temp_cap.read()
            if ret and frame is not None and frame.size > 0:
                print(f"SUCCESS: Connected to camera {i}")
                cap = temp_cap
                working_index = i
                break
            else:
                print(f"Camera at {i} opened but sent no data.")
                temp_cap.release()
        else:
            print(f"No camera found at index {i}")

    if cap is None:
        print("\nCRITICAL ERROR: Could not interact with any camera.")
        print("POSSIBLE CAUSES:")
        print("1. The camera is locked by another app (Zoom, Teams, previous python script).")
        print("2. The USB connection is loose.")
        print("SOLUTION: Try unplugging the camera and plugging it back in.")
        return

    # 3. Main Loop
    print("\nStarting detection loop. Press 'q' to quit.")
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret or frame is None:
                print("Lost connection to camera.")
                break

            # Image Pre-processing
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray) # Improves contrast

            # Detection Parameters
            # slightly lower minNeighbors (4) for better recall
            scale_factor = 1.1
            min_neigh = 4 
            min_size = (30, 30)

            faces = face_cascade.detectMultiScale(gray, scale_factor, min_neigh, 0, min_size)
            
            # Optional: Profile detection for side faces
            if not profile_cascade.empty():
                side_faces = profile_cascade.detectMultiScale(gray, scale_factor, min_neigh, 0, min_size)
                # Naive merge: if we really need it. For now, let's stick to frontal 
                # to keep it fast, or merge if user requested "correct count" strongly.
                # Let's merge them simply.
                if len(side_faces) > 0:
                    import numpy as np
                    if len(faces) == 0:
                        faces = side_faces
                    else:
                        faces = np.concatenate((faces, side_faces))

            # Filter duplicates (basic overlap check)
            # This is a simplified non-max suppression
            final_faces = []
            for (x, y, w, h) in faces:
                is_duplicate = False
                center_x, center_y = x + w/2, y + h/2
                for (fx, fy, fw, fh) in final_faces:
                    fc_x, fc_y = fx + fw/2, fy + fh/2
                    dist = ((center_x - fc_x)**2 + (center_y - fc_y)**2)**0.5
                    if dist < w/2: # if centers are close
                        is_duplicate = True
                        break
                if not is_duplicate:
                    final_faces.append((x, y, w, h))

            # Draw
            for (x, y, w, h) in final_faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)

            # Count
            count = len(final_faces)
            cv2.putText(frame, f"Head Count: {count}", (20, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            
            cv2.putText(frame, "Press 'q' to quit", (20, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.imshow('Robust Head Counter', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except Exception as e:
        print(f"An error occurred in the main loop: {e}")
    
    finally:
        # 4. Cleanup guaranteed
        print("Releasing camera resources...")
        if cap:
            cap.release()
        cv2.destroyAllWindows()
        print("Camera released. Exiting.")

if __name__ == "__main__":
    main()

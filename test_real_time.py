from ultralytics import YOLO
import cv2
import numpy as np

model_detect = YOLO("yolo11n.pt")
model_pose   = YOLO("yolo11n-pose.pt")

print("✅ Модели загружены. Запускаю веб-камеру... (Q — выход)")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

prev_frame = None
prev_keypoints = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Детекция людей
    results = model_detect(frame, conf=0.5, verbose=False)
    annotated = results[0].plot()

    person_count = len([box for box in results[0].boxes if int(box.cls) == 0])

    # Детекция движения
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)
    motion_level = 0
    if prev_frame is not None:
        frame_delta = cv2.absdiff(prev_frame, gray)
        motion_level = np.sum(frame_delta > 30) / 255
    prev_frame = gray

    # Улучшенная детекция драки
    pose_results = model_pose(frame, conf=0.5, verbose=False)
    fight_detected = False
    aggression = 0

    if len(pose_results[0].keypoints) >= 2:
        current_kpts = pose_results[0].keypoints.xy.cpu().numpy()
        if prev_keypoints is not None and len(prev_keypoints) >= 2:
            for i in range(min(len(current_kpts), len(prev_keypoints))):
                if current_kpts[i].shape[0] > 10:
                    wrist_speed = np.linalg.norm(current_kpts[i][9:11] - prev_keypoints[i][9:11])
                    if wrist_speed > 35:
                        aggression += 1
            for i in range(len(current_kpts)):
                for j in range(i+1, len(current_kpts)):
                    dist = np.linalg.norm(np.mean(current_kpts[i], axis=0) - np.mean(current_kpts[j], axis=0))
                    if dist < 250:
                        aggression += 2
        prev_keypoints = current_kpts.copy()
        if aggression >= 4:
            fight_detected = True

    # === НОРМАЛЬНЫЕ НАДПИСИ (без кракозябр) ===
    cv2.putText(annotated, f"People: {person_count}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    cv2.putText(annotated, f"Motion: {int(motion_level)}", (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)

    if fight_detected:
        cv2.putText(annotated, "⚠️ FIGHT!", (20, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 255), 5)
    elif aggression > 0:
        cv2.putText(annotated, f"Aggression: {aggression}", (20, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 2)

    cv2.imshow("YOLO11n Real-Time Detection", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Тест завершён")

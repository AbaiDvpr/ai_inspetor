#!/usr/bin/env python3
"""Добавить нового человека в known_faces/. Использование: python add_face.py 920312345678"""

import argparse

import cv2

from detection_system import DetectionSystem, open_video_capture


def main() -> None:
    parser = argparse.ArgumentParser(description="Добавить лицо нового человека в known_faces/")
    parser.add_argument("iin", help="ИИН человека (например 920312345678)")
    parser.add_argument("--source", default="0", help="Камера (0 = веб-камера)")
    args = parser.parse_args()

    source: str | int = int(args.source) if args.source.isdigit() else args.source
    system = DetectionSystem(source=source)

    cap = open_video_capture(source)
    if not cap.isOpened():
        print(f"❌ Не удалось открыть камеру: {source}")
        return

    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print(f"📷 Добавляем ИИН {args.iin}")
    print("   Встаньте перед камерой → SPACE = сохранить, Q = выход")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        preview = system.process_frame(frame)
        cv2.putText(
            preview,
            f"SPACE = save IIN {args.iin}",
            (20, preview.shape[0] - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )
        cv2.imshow("Add new person", preview)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("Отменено")
            break
        if key == ord(" "):
            if system.enroll_from_frame(frame, args.iin):
                print(f"✅ Готово! Фото сохранено в known_faces/{args.iin}.jpg")
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

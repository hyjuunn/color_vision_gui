# save as probe_cam.py, run: python probe_cam.py
import cv2, time
def try_open(idx, backend):
    cap = cv2.VideoCapture(idx, backend)
    ok_open = cap.isOpened()
    ok_read, _ = (False, None)
    if ok_open:
        # warm-up a few frames
        for _ in range(10):
            ok_read, frame = cap.read()
            if ok_read: break
            time.sleep(0.05)
    cap.release()
    return ok_open, ok_read

for backend_name, backend in [("CAP_AVFOUNDATION", cv2.CAP_AVFOUNDATION), ("CAP_ANY", cv2.CAP_ANY)]:
    print(f"\nBackend: {backend_name}")
    for idx in range(0, 4):
        o, r = try_open(idx, backend)
        print(f"  index {idx}: opened={o}, read={r}")
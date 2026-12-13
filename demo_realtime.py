"""Real-time YOLOv8 demo: live webcam / video / stream -> annotated, recorded video with FPS overlay."""
import argparse, time, cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="best.pt"); ap.add_argument("--source", default="0", help="0 = webcam, or video path / RTSP / http URL")
ap.add_argument("--imgsz", type=int, default=640); ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--seconds", type=float, default=18); ap.add_argument("--out", default="demo_video.mp4")
ap.add_argument("--show", type=int, default=1, help="show live window (1) or not (0)")
a = ap.parse_args()

model = YOLO(a.weights)
cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
assert cap.isOpened(), "cannot open source"
frames, fps_s, t_start = [], 0.0, time.time()
while time.time() - t_start < a.seconds:
    ok, frame = cap.read()
    if not ok: break
    t0 = time.time()
    r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
    out = r.plot()                                   # boxes + class labels + confidence scores
    dt = time.time() - t0; fps_s = 1/dt if fps_s == 0 else 0.9*fps_s + 0.1/dt
    cv2.putText(out, f"FPS: {fps_s:.1f}  objects: {len(r.boxes)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)
    frames.append(cv2.imencode(".jpg", out)[1])      # buffer compressed frames, write at the true achieved fps
    if a.show:
        cv2.imshow("YOLOv8 fine-tuned - real-time", out)
        if cv2.waitKey(1) & 0xFF == ord("q"): break
elapsed = time.time() - t_start; cap.release(); cv2.destroyAllWindows()
real_fps = len(frames) / elapsed
h, w = cv2.imdecode(frames[0], 1).shape[:2]
vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), real_fps, (w, h))
for f in frames: vw.write(cv2.imdecode(f, 1))
vw.release(); print(f"saved {a.out}: {len(frames)} frames, {elapsed:.1f}s, {real_fps:.1f} FPS")

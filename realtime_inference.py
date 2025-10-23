import argparse
import time
import threading
from typing import Generator, List, Optional

import gradio as gr
import numpy as np
from PIL import Image
import supervision as sv
from ultralytics import YOLOE
import cv2
import torch

# =========================
# Orbbec SDK
# =========================
try:
    import pyorbbecsdk  # type: ignore
    from pyorbbecsdk import (
        Pipeline, Config, OBError,
        OBSensorType, OBFormat, FrameSet
    )  # type: ignore
    HAS_OBSDK = True
except Exception:
    HAS_OBSDK = False


# =========================
# Utils
# =========================
def normalize_prompts(text: str) -> List[str]:
    if not text:
        return []
    for s in [",", "\n", ";"]:
        text = text.replace(s, "|")
    return [t.strip() for t in text.split("|") if t.strip()]


def annotate(image_pil: Image.Image, det: sv.Detections, class_names: List[str]) -> Image.Image:
    res_wh = image_pil.size
    thickness = sv.calculate_optimal_line_thickness(resolution_wh=res_wh)
    text_scale = sv.calculate_optimal_text_scale(resolution_wh=res_wh)

    labels = []
    has_names = "class_name" in det.data
    confs = det.confidence if det.confidence is not None else []
    for i, conf in enumerate(confs):
        if has_names:
            name = det.data["class_name"][i]
        else:
            cid = int(det.class_id[i]) if det.class_id is not None else -1
            name = class_names[cid] if 0 <= cid < len(class_names) else f"id:{cid}"
        labels.append(f"{name} {float(conf):.2f}")

    canvas = image_pil.copy()
    canvas = sv.MaskAnnotator(color_lookup=sv.ColorLookup.INDEX, opacity=0.4).annotate(scene=canvas, detections=det)
    canvas = sv.BoxAnnotator(color_lookup=sv.ColorLookup.INDEX, thickness=thickness).annotate(scene=canvas, detections=det)
    canvas = sv.LabelAnnotator(color_lookup=sv.ColorLookup.INDEX, text_scale=text_scale, smart_position=True)\
        .annotate(scene=canvas, detections=det, labels=labels)
    return canvas


# =========================
# Camera Backends
# =========================
class CameraBase:
    def open(self): ...
    def read(self) -> Optional[np.ndarray]: ...
    def close(self): ...


class OrbbecCamera(CameraBase):
    def __init__(self, width: int = 1280, height: int = 720, fps: int = 30):
        if not HAS_OBSDK:
            raise RuntimeError("pyorbbecsdk not available")
        self.width, self.height, self.fps = width, height, fps
        self.pipeline, self.config = None, None

        F = OBFormat
        def fmt(name: str, fallback: str):
            return getattr(F, name, getattr(F, fallback))

        self.FMT_RGB  = fmt("RGB888", "RGB")
        self.FMT_YUYV = fmt("YUYV", "YUYV")
        self.FMT_MJPG = fmt("MJPG", "MJPG")
        self.FMT_BGRA = fmt("BGRA", "BGRA")
        self.FMT_NV12 = fmt("NV12", "NV12")

    def open(self):
        pipeline = Pipeline()
        config = Config()
        plist = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)

        preferred = [
            (self.FMT_RGB,  self.width, self.height, self.fps),
            (self.FMT_YUYV, self.width, self.height, self.fps),
            (self.FMT_MJPG, self.width, self.height, self.fps),
            (self.FMT_BGRA, self.width, self.height, self.fps),
            (self.FMT_NV12, self.width, self.height, self.fps),
        ]

        chosen = None
        for fmt, w, h, fps in preferred:
            try:
                chosen = plist.get_video_stream_profile(w, h, fmt, fps)
                print(f"[INFO] Using profile: {fmt.name} {w}x{h}@{fps}")
                break
            except OBError:
                continue

        if chosen is None:
            chosen = plist.get_default_video_stream_profile()
            print("[WARN] Using fallback profile")

        config.enable_stream(chosen)
        pipeline.start(config)
        self.pipeline, self.config = pipeline, config

    def read(self) -> Optional[np.ndarray]:
        fs: FrameSet = self.pipeline.wait_for_frames(100)
        if fs is None:
            return None
        cf = fs.get_color_frame()
        if cf is None:
            return None

        fmt = cf.get_format()
        buf = np.frombuffer(cf.get_data(), dtype=np.uint8)
        h, w = cf.get_height(), cf.get_width()

        if fmt in (self.FMT_RGB, getattr(OBFormat, "RGB", self.FMT_RGB)):
            return buf.reshape((h, w, 3))
        elif fmt == self.FMT_YUYV:
            return cv2.cvtColor(buf.reshape((h, w, 2)), cv2.COLOR_YUV2RGB_YUY2)
        elif fmt == self.FMT_MJPG:
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        elif fmt == self.FMT_BGRA:
            return cv2.cvtColor(buf.reshape((h, w, 4)), cv2.COLOR_BGRA2RGB)
        elif fmt == self.FMT_NV12:
            return cv2.cvtColor(buf.reshape((int(h * 1.5), w)), cv2.COLOR_YUV2RGB_NV12)
        return None

    def close(self):
        if self.pipeline:
            self.pipeline.stop()
        self.pipeline, self.config = None, None


class OpenCVCamera(CameraBase):
    def __init__(self, index: int, width: int, height: int, fps: int):
        self.index, self.width, self.height, self.fps = index, width, height, fps
        self.cap = None

    def open(self):
        cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera index {self.index}")
        self.cap = cap

    def read(self) -> Optional[np.ndarray]:
        ok, frame_bgr = self.cap.read()
        if not ok:
            return None
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def close(self):
        if self.cap:
            self.cap.release()
        self.cap = None


def make_camera(prefer_orbbec: bool, cam_index: int, w: int, h: int, fps: int) -> CameraBase:
    if HAS_OBSDK and prefer_orbbec:
        return OrbbecCamera(w, h, fps)
    return OpenCVCamera(cam_index, w, h, fps)


# =========================
# Preview Manager
# =========================
class PreviewManager:
    def __init__(self, prefer_orbbec: bool, cam_index: int, w: int, h: int, fps: int):
        self.cam = make_camera(prefer_orbbec, cam_index, w, h, fps)
        self.frame_lock = threading.Lock()
        self.latest_frame: Optional[np.ndarray] = None
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self._cap_fps_ema = 0.0
        self._last_ts = None

    def start(self):
        if self.running:
            return
        self.running = True
        self.cam.open()

        def _loop():
            while self.running:
                try:
                    f = self.cam.read()
                    now = time.time()
                    if self._last_ts is not None:
                        inst = 1.0 / max(1e-6, (now - self._last_ts))
                        self._cap_fps_ema = 0.9 * self._cap_fps_ema + 0.1 * inst
                    self._last_ts = now
                    if f is not None:
                        with self.frame_lock:
                            self.latest_frame = f
                    else:
                        time.sleep(0.004)
                except Exception:
                    time.sleep(0.01)
            self.cam.close()

        self.thread = threading.Thread(target=_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.cam.close()

    def get_latest(self) -> Optional[np.ndarray]:
        with self.frame_lock:
            return None if self.latest_frame is None else self.latest_frame.copy()

    def get_capture_fps(self) -> float:
        return float(self._cap_fps_ema)


# =========================
# Inference Controller
# =========================
class InferenceController:
    def __init__(self, checkpoint: str, device: str, pm: PreviewManager):
        self.checkpoint = checkpoint
        self.device = device
        self.pm = pm
        self.model: Optional[YOLOE] = None
        self.prompts: List[str] = ["person"]
        self.conf = 0.25
        self.iou = 0.45
        self.infer_running = False
        self._warmup_frames_default = 3
        self._warmup_left = 0
        self._model_lock = threading.Lock()

    def _new_model(self) -> YOLOE:
        if self.model is not None:
            try:
                del self.model
            except Exception:
                pass
            self.model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        m = YOLOE(self.checkpoint)
        m.to(self.device)
        return m

    def start_infer(self, prompts_text: str, conf: float, iou: float):
        plist = normalize_prompts(prompts_text) or ["person"]
        self.prompts = plist
        self.conf = float(conf)
        self.iou = float(iou)
        with self._model_lock:
            self.model = self._new_model()
            self.model.set_classes(self.prompts, self.model.get_text_pe(self.prompts))
        self.infer_running = True
        self._warmup_left = self._warmup_frames_default

    def stop_infer(self):
        self.infer_running = False
        self._warmup_left = 0
        with self._model_lock:
            if self.model is not None:
                try:
                    del self.model
                except Exception:
                    pass
                self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run_once(self, frame_rgb: np.ndarray) -> Image.Image:
        pil_in = Image.fromarray(frame_rgb)
        if not self.infer_running:
            return pil_in
        if self._warmup_left > 0:
            self._warmup_left -= 1
            return pil_in
        try:
            with self._model_lock:
                if self.model is None:
                    return pil_in
                results = self.model.predict(pil_in, conf=self.conf, iou=self.iou, verbose=False)
            det = sv.Detections.from_ultralytics(results[0])
            if "class_name" not in det.data:
                det.data["class_name"] = np.array(
                    [self.prompts[int(cid)] if 0 <= int(cid) < len(self.prompts) else "unknown" for cid in det.class_id],
                    dtype=object
                )
            return annotate(pil_in, det, self.prompts) if len(det) > 0 else pil_in
        except Exception:
            return pil_in


# =========================
# Gradio App
# =========================
def build_app(checkpoint: str, device: str, prefer_orbbec: bool, cam_index: int, w: int, h: int, fps: int):
    pm = PreviewManager(prefer_orbbec, cam_index, w, h, fps)
    ctrl = InferenceController(checkpoint, device, pm)

    with gr.Blocks(title="YOLO-E Live Inference") as demo:
        with gr.Row():
            with gr.Column(scale=5):
                status_md = gr.Markdown("**Not inferencing**")
                fps_md = gr.Markdown("FPS: 0.0 | Capture: 0.0")
                live_out = gr.Image(type="pil", label="Live View", streaming=True)

            with gr.Column(scale=3):
                gr.Markdown("**Enter Text Prompt**")
                prompts = gr.Textbox(label="Text Prompts", value="person,bus", lines=4)
                conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence")
                iou = gr.Slider(0.1, 0.9, value=0.45, step=0.05, label="IoU")
                with gr.Row():
                    btn_start = gr.Button("Start Inference", variant="primary")
                    btn_stop = gr.Button("Stop Inference", variant="stop")

        # unified stream
        def unified_stream() -> Generator[tuple, None, None]:
            pm.start()
            proc_fps_ema = 0.0
            last = time.time()
            blank = np.zeros((h, w, 3), dtype=np.uint8)
            yield Image.fromarray(blank), "FPS: 0.0 | Capture: 0.0"
            while True:
                frame = pm.get_latest()
                if frame is None:
                    time.sleep(0.005)
                    continue
                t0 = time.time()
                img = ctrl.run_once(frame)
                t1 = time.time()
                inst = 1.0 / max(1e-6, (t1 - last))
                proc_fps_ema = 0.9 * proc_fps_ema + 0.1 * inst
                last = t1
                cap_fps = pm.get_capture_fps()
                fps_text = f"**FPS:** {proc_fps_ema:.1f} | **Capture:** {cap_fps:.1f}"
                yield img, fps_text

        demo.load(fn=unified_stream, inputs=None, outputs=[live_out, fps_md])

        def on_start(prompts_text, conf_val, iou_val):
            ctrl.start_infer(prompts_text, conf_val, iou_val)
            return gr.update(value="**Inference running...**")

        def on_stop():
            ctrl.stop_infer()
            return gr.update(value="**Not inferencing**")

        btn_start.click(fn=on_start, inputs=[prompts, conf, iou], outputs=[status_md])
        btn_stop.click(fn=on_stop, inputs=None, outputs=[status_md])

    return demo


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="yoloe-v8l-seg.pt")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--prefer-orbbec", action="store_true")
    ap.add_argument("--camera-index", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app = build_app(
        checkpoint=args.checkpoint,
        device=args.device,
        prefer_orbbec=args.prefer_orbbec,
        cam_index=args.camera_index,
        w=args.width,
        h=args.height,
        fps=args.fps,
    )
    app.queue(max_size=32)
    app.launch(
        server_name=args.host,
        server_port=args.port,
        inbrowser=False,
        share=False,
        max_threads=2,
    )

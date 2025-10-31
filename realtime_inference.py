import argparse
import time
import threading
import queue
from typing import Generator, List, Optional, Tuple

import gradio as gr
import numpy as np
from PIL import Image
import supervision as sv
from ultralytics import YOLOE
import cv2
import torch

# =========================
# Open3D
# =========================
try:
    import open3d as o3d
    HAS_O3D = True
except Exception:
    HAS_O3D = False

VOXEL_SIZE_M = 0.03  # 5 cm

# =========================
# Orbbec SDK
# =========================
try:
    # import pyorbbecsdk  # type: ignore
    from pyorbbecsdk import *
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
# Camera Backends (RGB + Depth)
# =========================
class CameraBase:
    def open(self): ...
    def read(self) -> Optional[np.ndarray]: ...
    def close(self): ...
    def read_pair(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        return self.read(), None


class OrbbecCamera(CameraBase):
    def __init__(self, width: int = 1280, height: int = 720, fps: int = 30):
        if not HAS_OBSDK:
            raise RuntimeError("pyorbbecsdk not available")
        self.width, self.height, self.fps = width, height, fps
        self.pipeline, self.config = None, None

        self.has_depth = False
        self._depth_intr = None  # intrinsics cache

        F = OBFormat
        def fmt(name: str, fallback: str):
            return getattr(F, name, getattr(F, fallback))

        self.FMT_RGB  = fmt("RGB888", "RGB")
        self.FMT_YUYV = fmt("YUYV", "YUYV")
        self.FMT_MJPG = fmt("MJPG", "MJPG")
        self.FMT_BGRA = fmt("BGRA", "BGRA")
        self.FMT_NV12 = fmt("NV12", "NV12")
        self.FMT_Y16  = getattr(F, "Y16", None)  # depth: Y16

    def open(self):
        pipeline = Pipeline()
        device = pipeline.get_device()
        config = Config()
        device_pid = device.get_device_info().get_pid()

        # color
        plist = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        preferred = [
            (self.FMT_MJPG,  self.width, self.height, self.fps),
            (self.FMT_RGB,   self.width, self.height, self.fps),
            (self.FMT_BGRA,  self.width, self.height, self.fps),
            (self.FMT_NV12,  self.width, self.height, self.fps),
            (self.FMT_YUYV,  self.width, self.height, self.fps),
        ]
        chosen = None
        for fmt, w, h, fps in preferred:
            try:
                chosen = plist.get_video_stream_profile(w, h, fmt, fps)
                print(f"[INFO] Using color profile: {fmt.name} {w}x{h}@{fps}")
                break
            except OBError:
                continue
        if chosen is None:
            chosen = plist.get_default_video_stream_profile()
            print("[WARN] Using fallback color profile")
        config.enable_stream(chosen)

        # depth: Y16 640x576@30
        try:
            dplist = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
            dprof = dplist.get_video_stream_profile(640, 576, self.FMT_Y16, 30)
            config.enable_stream(dprof)
            self.has_depth = True
            print("[INFO] Enabled depth: Y16 640x576@30")
        except Exception as e:
            print("[WARN] depth stream not enabled:", e)
            self.has_depth = False
            
        if args.mode == "HW":
            if device_pid == 0x066B:
                config.set_align_mode(OBAlignMode.SW_MODE); print("[camera_node] PID 0x066B → SW align")
            else:
                config.set_align_mode(OBAlignMode.HW_MODE)
        elif args.mode == "SW":
            config.set_align_mode(OBAlignMode.SW_MODE)
        else:
            config.set_align_mode(OBAlignMode.DISABLE)
            
        if args.enable_sync:
            try:
                pipeline.enable_frame_sync()
            except Exception as e:
                print("[camera_node] enable_frame_sync failed:", e)


        pipeline.start(config)
        self.pipeline, self.config = pipeline, config

        # intrinsics (depth)
        try:
            cam_param = pipeline.get_camera_param()
            self._depth_intr = cam_param.depth_intrinsic
            print(f"[INFO] Depth intrinsics: fx={self._depth_intr.fx:.2f}, fy={self._depth_intr.fy:.2f}, "
                  f"cx={self._depth_intr.cx:.2f}, cy={self._depth_intr.cy:.2f}")
        except Exception as e:
            print("[WARN] failed to get depth intrinsics:", e)

    def _decode_color_from_frame(self, cf) -> Optional[np.ndarray]:
        try:
            fmt = cf.get_format()
        except Exception:
            fmt = None
        buf = np.frombuffer(cf.get_data(), dtype=np.uint8)
        h, w = cf.get_height(), cf.get_width()

        if fmt == OBFormat.MJPG:
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        elif fmt in (self.FMT_RGB, getattr(OBFormat, "RGB", self.FMT_RGB)):
            if buf.size >= h * w * 3:
                return buf.reshape((h, w, 3))
        elif fmt == self.FMT_BGRA:
            if buf.size >= h * w * 4:
                return cv2.cvtColor(buf.reshape((h, w, 4)), cv2.COLOR_BGRA2RGB)
        elif fmt == self.FMT_NV12:
            if buf.size >= int(h * 1.5) * w:
                return cv2.cvtColor(buf.reshape((int(h * 1.5), w)), cv2.COLOR_YUV2RGB_NV12)
        elif fmt == self.FMT_YUYV:
            if buf.size >= h * w * 2:
                return cv2.cvtColor(buf.reshape((h, w, 2)), cv2.COLOR_YUV2RGB_YUY2)
        return None

    def read(self) -> Optional[np.ndarray]:
        fs: FrameSet = self.pipeline.wait_for_frames(300)
        if fs is None:
            return None
        cf = fs.get_color_frame()
        if cf is None:
            return None
        return self._decode_color_from_frame(cf)

    def read_pair(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        fs: FrameSet = self.pipeline.wait_for_frames(300)
        if fs is None:
            return None, None

        # RGB (같은 frameset에서 꺼내 디코드)
        rgb = None
        cf = fs.get_color_frame()
        if cf is not None:
            rgb = self._decode_color_from_frame(cf)

        # Depth (Y16 → meters) + 스케일 자동 보정
        depth_m = None
        if self.has_depth:
            df = fs.get_depth_frame()
            if df is not None:
                dbuf = np.frombuffer(df.get_data(), dtype=np.uint16)
                dh, dw = df.get_height(), df.get_width()  # 576, 640
                if dbuf.size >= dh * dw:
                    depth_raw = dbuf.reshape((dh, dw)).astype(np.float32)
                    s = 0.001
                    try:
                        scale = df.get_value_scale()
                        if scale and scale > 0:
                            s = float(scale)
                    except Exception:
                        pass
                    depth_m = depth_raw * s

                    # --- 처음 한 번 통계 찍고, 이상하면 자동 보정 ---
                    if not hasattr(self, "_depth_checked"):
                        self._depth_checked = True
                        nz = depth_m[depth_m > 0]
                        if nz.size:
                            dmin, dmed, dmax = float(nz.min()), float(np.median(nz)), float(nz.max())
                            print(f"[DEPTH] scale={s} -> min={dmin:.4f} med={dmed:.4f} max={dmax:.4f}")
                            if dmed > 100:      # 아마 mm 단위
                                depth_m = depth_raw * 0.001
                                print("[DEPTH] auto-fix: using 0.001 (mm→m)")
                            elif dmed > 10 and dmax > 1000:
                                depth_m = depth_raw * 0.0001
                                print("[DEPTH] auto-fix: using 0.0001")
                        else:
                            print("[DEPTH] all zeros? check depth stream!")
        return rgb, depth_m

    def get_intrinsics(self) -> Tuple[float, float, float, float]:
        i = self._depth_intr
        if i is not None:
            try:
                return float(i.fx), float(i.fy), float(i.cx), float(i.cy)
            except Exception:
                pass
        return 503.63, 503.51, 324.66, 336.36  # fallback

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
        self.latest_depth: Optional[np.ndarray] = None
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
                    if hasattr(self.cam, "read_pair"):
                        rgb, depth = self.cam.read_pair()
                    else:
                        rgb, depth = self.cam.read(), None

                    now = time.time()
                    if self._last_ts is not None:
                        inst = 1.0 / max(1e-6, (now - self._last_ts))
                        self._cap_fps_ema = 0.9 * self._cap_fps_ema + 0.1 * inst
                    self._last_ts = now

                    if rgb is not None:
                        with self.frame_lock:
                            self.latest_frame = rgb
                            if depth is not None:
                                self.latest_depth = depth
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

    def get_latest_pair(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        with self.frame_lock:
            rgb = None if self.latest_frame is None else self.latest_frame.copy()
            depth = None if self.latest_depth is None else self.latest_depth.copy()
            return rgb, depth

    def get_capture_fps(self) -> float:
        return float(self._cap_fps_ema)

    def get_intrinsics(self) -> Tuple[float, float, float, float]:
        if hasattr(self.cam, "get_intrinsics"):
            return self.cam.get_intrinsics()
        return 503.63, 503.51, 324.66, 336.36


# =========================
# Inference Controller (mask 공유)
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

        self._latest_obj_mask: Optional[np.ndarray] = None  # RGB 해상도
        self._mask_lock = threading.Lock()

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

    def _update_latest_mask(self, results, rgb_shape: Tuple[int, int]):
        H, W = rgb_shape
        union = None

        ul_res = results[0]
        if getattr(ul_res, "masks", None) is not None and getattr(ul_res.masks, "data", None) is not None:
            m = ul_res.masks.data  # (N, Hm, Wm)
            if isinstance(m, torch.Tensor):
                m = m.detach().cpu().numpy()
            m = m > 0.5
            if m.shape[1:] != (H, W):
                m = np.stack([cv2.resize(mi.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for mi in m], axis=0)
            union = m.any(axis=0)

        if union is None:
            det = sv.Detections.from_ultralytics(ul_res)
            if hasattr(det, "mask") and det.mask is not None and len(det) > 0:
                m = det.mask
                if m.shape[-2:] != (H, W):
                    m = np.stack([cv2.resize(mi.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for mi in m], axis=0)
                union = m.any(axis=0)

        if union is None:
            union = np.zeros((H, W), dtype=bool)
            if getattr(ul_res, "boxes", None) is not None and getattr(ul_res.boxes, "xyxy", None) is not None:
                xyxy = ul_res.boxes.xyxy.detach().cpu().numpy().astype(int)
                for x1, y1, x2, y2 in xyxy:
                    x1 = int(np.clip(x1, 0, W - 1))
                    x2 = int(np.clip(x2, 0, W - 1))
                    y1 = int(np.clip(y1, 0, H - 1))
                    y2 = int(np.clip(y2, 0, H - 1))
                    if x2 > x1 and y2 > y1:
                        union[y1:y2, x1:x2] = True

        with self._mask_lock:
            self._latest_obj_mask = union

    def get_latest_mask(self) -> Optional[np.ndarray]:
        with self._mask_lock:
            return None if self._latest_obj_mask is None else self._latest_obj_mask.copy()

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
        I = self._warmup_frames_default  # just to silence lints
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
        with self._mask_lock:
            self._latest_obj_mask = None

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
            self._update_latest_mask(results, rgb_shape=frame_rgb.shape[:2])

            det = sv.Detections.from_ultralytics(results[0])
            if "class_name" not in det.data:
                det.data["class_name"] = np.array(
                    [self.prompts[int(cid)] if 0 <= int(cid) < len(self.prompts) else "unknown"
                     for cid in det.class_id],
                    dtype=object
                )
            return annotate(pil_in, det, self.prompts) if len(det) > 0 else pil_in
        except Exception:
            return pil_in


# =========================
# Open3D Viewer (렌더 스레드)
# =========================
class O3DPointCloudViewer:
    def __init__(self, title="Detected PointCloud (Open3D)", voxel_size=0.05, show_beacon=True):
        self.title = title
        self.voxel = float(voxel_size)
        self.show_beacon = bool(show_beacon)
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.q: "queue.Queue[Tuple[np.ndarray, np.ndarray]]" = queue.Queue(maxsize=1)
        self._vis = None
        self._pcd = None
        self._pcd_beacon = None
        self._axes = None
        self._fitted_once = False

    def start(self):
        if not HAS_O3D:
            print("[WARN] Open3D not available. 3D viewer disabled.")
            return
        if self.running:
            return
        self.running = True
        self._fitted_once = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.thread = None

    def update(self, pts_xyz: np.ndarray, cols_rgb01: np.ndarray):
        if not self.running or not HAS_O3D:
            return
        # 최신 데이터만 유지
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass
        try:
            self.q.put_nowait((pts_xyz.astype(np.float32), cols_rgb01.astype(np.float32)))
        except queue.Full:
            pass

    def _run(self):
        import open3d as o3d
        self._vis = o3d.visualization.Visualizer()
        self._vis.create_window(self.title, width=960, height=720, visible=True)

        # 주 PCD
        self._pcd = o3d.geometry.PointCloud()
        self._vis.add_geometry(self._pcd)

        # 좌표축(1 m)
        self._axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])
        self._vis.add_geometry(self._axes)

        opt = self._vis.get_render_option()
        opt.point_size = 6.0     # 큼지막하게
        opt.background_color = np.array([1.0, 1.0, 1.0])  # 흰 배경

        # 처음 카메라 시점: (0,0,1)을 보도록 고정
        ctr = self._vis.get_view_control()
        ctr.set_lookat([0.0, 0.0, 1.0])
        ctr.set_front([0.0, 0.0, -1.0])   # 카메라가 -Z를 바라봄
        ctr.set_up([0.0, -1.0, 0.0])      # 화면 위쪽을 -Y로
        ctr.set_zoom(0.6)

        while self.running:
            updated = False
            try:
                data = self.q.get(timeout=0.03)
                updated = True
            except queue.Empty:
                data = None

            if updated and data is not None:
                xyz, rgb = data
                # Open3D는 float64 선호(색은 0~1)
                xyz = xyz.astype(np.float64)
                rgb = np.clip(rgb, 0.0, 1.0).astype(np.float64)

                self._pcd.points = o3d.utility.Vector3dVector(xyz)
                self._pcd.colors = o3d.utility.Vector3dVector(rgb)
                self._vis.update_geometry(self._pcd)

            self._vis.poll_events()
            self._vis.update_renderer()
            time.sleep(0.01)

        try:
            self._vis.destroy_window()
        except Exception:
            pass
        self._vis = None
        self._pcd = None
        self._pcd_beacon = None
        self._axes = None



def make_detected_pointcloud(
    rgb: np.ndarray, depth: np.ndarray, mask_rgb: np.ndarray,
    fx: float, fy: float, cx: float, cy: float,
    voxel_size: float, show_all: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """
    - show_all=True → 전체 RGBD 포인트클라우드 (mask 무시)
    - show_all=False → mask 영역만 추출하되, mask 부분은 빨간색으로 표시
    """
    Hd, Wd = depth.shape
    Hr, Wr = rgb.shape[:2]
    aligned = (Hd == Hr) and (Wd == Wr)

    if aligned:
        mask_d = (mask_rgb > 0)
        if mask_d.shape != depth.shape:
            mask_d = cv2.resize(mask_d.astype(np.uint8), (Wd, Hd), interpolation=cv2.INTER_NEAREST) > 0
    else:
        mask_d = cv2.resize((mask_rgb > 0).astype(np.uint8), (Wd, Hd), interpolation=cv2.INTER_NEAREST) > 0

    z = depth.astype(np.float32)
    valid_all = (z > 0.01) & (z < 40.0)
    if not show_all:
        valid = valid_all & mask_d
    else:
        valid = valid_all

    valid_cnt = int(valid.sum())
    if valid_cnt == 0:
        print(f"[PCD] aligned={aligned} valid points=0")
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)

    v_idx, u_idx = np.where(valid)
    z_sel = z[v_idx, u_idx]
    u = u_idx.astype(np.float32)
    v = v_idx.astype(np.float32)

    x = (u - cx) / fx * z_sel
    y = (v - cy) / fy * z_sel

    if aligned:
        u_rgb = np.clip(u_idx, 0, Wr - 1)
        v_rgb = np.clip(v_idx, 0, Hr - 1)
    else:
        u_rgb = np.clip((u * (Wr / Wd)).astype(np.int32), 0, Wr - 1)
        v_rgb = np.clip((v * (Hr / Hd)).astype(np.int32), 0, Hr - 1)

    cols = rgb[v_rgb, u_rgb, :].astype(np.float32) / 255.0

    # 🔴 마스크 빨간색 처리 (show_all=False일 때만)
    if not show_all:
        for i in range(cols.shape[0]):
            cols[i] = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    # Open3D voxel downsample
    if HAS_O3D and voxel_size > 0:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.stack([x, y, z_sel], axis=1))
        pcd.colors = o3d.utility.Vector3dVector(cols)
        pcd = pcd.voxel_down_sample(voxel_size=float(voxel_size))
        xyz = np.asarray(pcd.points, dtype=np.float32)
        rgb01 = np.asarray(pcd.colors, dtype=np.float32)
    else:
        xyz = np.stack([x, y, z_sel], axis=1).astype(np.float32)
        rgb01 = cols.astype(np.float32)

    print(f"[PCD] aligned={aligned} show_all={show_all} out_points={xyz.shape[0]}")
    return xyz, rgb01



# =========================
# Gradio App
# =========================
def build_app(checkpoint: str, device: str, prefer_orbbec: bool, cam_index: int, w: int, h: int, fps: int, show_all: bool = False):
    pm = PreviewManager(prefer_orbbec, cam_index, w, h, fps)
    ctrl = InferenceController(checkpoint, device, pm)
    viewer = O3DPointCloudViewer(voxel_size=VOXEL_SIZE_M)

    with gr.Blocks(title="YOLO-E Live Inference + Open3D") as demo:
        with gr.Row():
            with gr.Column(scale=5):
                status_md = gr.Markdown("**Not inferencing**")
                fps_md = gr.Markdown("FPS: 0.0 | Capture: 0.0")
                live_out = gr.Image(type="pil", label="Live View", streaming=True)
                note3d = gr.Markdown(f"3D: Start 시 Open3D 창이 뜹니다 (mask 영역만, voxel={VOXEL_SIZE_M*100:.0f} mm).")

            with gr.Column(scale=3):
                gr.Markdown("**Enter Text Prompt**")
                prompts = gr.Textbox(label="Text Prompts", value="person,bus", lines=4)
                conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence")
                iou = gr.Slider(0.1, 0.9, value=0.45, step=0.05, label="IoU")
                prefer_o3d = gr.Checkbox(value=True, label="Use Open3D viewer")
                with gr.Row():
                    btn_start = gr.Button("Start Inference", variant="primary")
                    btn_stop = gr.Button("Stop Inference", variant="stop")

        # unified 2D preview + 3D 업데이트 트리거
        def unified_stream() -> Generator[tuple, None, None]:
            pm.start()
            proc_fps_ema = 0.0
            last = time.time()
            blank = np.zeros((h, w, 3), dtype=np.uint8)
            yield Image.fromarray(blank), "FPS: 0.0 | Capture: 0.0"
            frame_count = 0
            while True:
                frame = pm.get_latest()
                if frame is None:
                    time.sleep(0.005)
                    continue

                img = ctrl.run_once(frame)

                # 3D 갱신 (부하 줄이기 위해 N프레임마다)
                frame_count += 1
                if ctrl.infer_running and HAS_O3D and (frame_count % 2 == 0):
                    rgb, depth = pm.get_latest_pair()
                    mask_rgb = ctrl.get_latest_mask()
                    if rgb is not None and depth is not None and mask_rgb is not None and mask_rgb.any():
                        fx, fy, cx, cy = pm.get_intrinsics()
                        if show_all or mask_rgb is None or not mask_rgb.any():
                            mask_use = np.ones(rgb.shape[:2], dtype=bool)  # ✅ 전체 영역
                        else:
                            mask_use = mask_rgb
                        xyz, rgb01 = make_detected_pointcloud(rgb, depth, mask_use, fx, fy, cx, cy, VOXEL_SIZE_M, show_all=args.all)
                        if xyz.shape[0] > 0:
                            viewer.update(xyz, rgb01)

                now = time.time()
                inst = 1.0 / max(1e-6, (now - last))
                proc_fps_ema = 0.9 * proc_fps_ema + 0.1 * inst
                last = now
                cap_fps = pm.get_capture_fps()
                fps_text = f"**FPS:** {proc_fps_ema:.1f} | **Capture:** {cap_fps:.1f}"
                yield img, fps_text

        demo.load(fn=unified_stream, inputs=None, outputs=[live_out, fps_md])

        def on_start(prompts_text, conf_val, iou_val, use_o3d):
            ctrl.start_infer(prompts_text, conf_val, iou_val)
            if use_o3d:
                viewer.start()
            else:
                viewer.stop()
            return gr.update(value="**Inference running...**")

        def on_stop():
            ctrl.stop_infer()
            viewer.stop()
            return gr.update(value="**Not inferencing**")

        btn_start.click(fn=on_start, inputs=[prompts, conf, iou, prefer_o3d], outputs=[status_md])
        btn_stop.click(fn=on_stop, inputs=None, outputs=[status_md])

    return demo


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="yoloe-v8l-seg.pt")
    ap.add_argument("--mode", type=str, default="SW", choices=["HW", "SW", "NONE"])
    ap.add_argument("--enable_sync", type=bool, default=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--prefer-orbbec", action="store_true")
    ap.add_argument("--camera-index", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--all", action="store_true", help="Show full RGBD pointcloud instead of mask region")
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
        show_all=args.all,
    )
    app.queue(max_size=32)
    app.launch(
        server_name=args.host,
        server_port=args.port,
        inbrowser=False,
        share=False,
        max_threads=2,
    )

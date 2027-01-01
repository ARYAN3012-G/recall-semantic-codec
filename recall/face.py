"""Face location (YuNet) and motion extraction / rendering (LivePortrait)."""
import os
import sys
import urllib.request
from pathlib import Path
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
LP = Path(os.environ.get("LIVEPORTRAIT_DIR", ROOT / "third_party" / "LivePortrait"))
LIP = [6, 12, 14, 17, 19, 20]                       # LivePortrait's lip keypoints
REST = [i for i in range(21) if i not in LIP]
YUNET = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"


def detector(size):
    p = Path.home() / ".cache" / "recall" / "yunet.onnx"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(YUNET, p)
    return cv2.FaceDetectorYN.create(str(p), "", size, 0.7)


def face_square(box_frames):
    """One fixed square crop (cx, cy, size) for the whole clip, in box coordinates."""
    h, w = box_frames[0].shape[:2]
    d, found = detector((2 * w, 2 * h)), []
    for f in box_frames[:: max(1, len(box_frames) // 40)]:
        r = d.detect(cv2.resize(f, (2 * w, 2 * h)))[1]
        if r is not None:
            found.append(max(r, key=lambda q: q[2] * q[3])[:4] / 2)
    if not found:
        raise RuntimeError("No face found in the speaker box")
    x, y, fw, fh = np.median(found, 0)
    s = int(round(2.2 * max(fw, fh)))
    return [int(round(x + fw / 2)), int(round(y + fh / 2 - 0.05 * s)), s]


def crop(img, sq):
    cx, cy, s = sq
    p = s
    q = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REPLICATE)
    x, y = cx - s // 2 + p, cy - s // 2 + p
    return q[y:y + s, x:x + s]


def paste(base, patch, sq):
    """Blend a rendered square back into the speaker box with a feathered edge."""
    cx, cy, s = sq
    h, w = base.shape[:2]
    ramp = np.clip(np.minimum(np.arange(s), np.arange(s)[::-1]) / (0.12 * s), 0, 1)
    m = np.minimum.outer(ramp, ramp)
    x, y = cx - s // 2, cy - s // 2
    # Where the square meets the edge of the box there is no seam to hide.
    if y + s >= h: m[s // 2:] = np.tile(ramp, (s - s // 2, 1))
    if y <= 0: m[: s // 2] = np.tile(ramp, (s // 2, 1))
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + s), min(h, y + s)
    a = m[y0 - y:y1 - y, x0 - x:x1 - x, None]
    out = base.copy()
    out[y0:y1, x0:x1] = (a * patch[y0 - y:y1 - y, x0 - x:x1 - x] + (1 - a) * base[y0:y1, x0:x1] + .5).astype(np.uint8)
    return out


class Portrait:
    def __init__(self):
        from huggingface_hub import snapshot_download
        sys.path.insert(0, str(LP))
        from src.config.inference_config import InferenceConfig
        from src.live_portrait_wrapper import LivePortraitWrapper
        w = snapshot_download("KwaiVGI/LivePortrait", allow_patterns=["liveportrait/*"]) + "/liveportrait/"
        b = w + "base_models/"
        self.m = LivePortraitWrapper(InferenceConfig(
            checkpoint_F=b + "appearance_feature_extractor.pth", checkpoint_M=b + "motion_extractor.pth",
            checkpoint_G=b + "spade_generator.pth", checkpoint_W=b + "warping_module.pth",
            checkpoint_S=w + "retargeting_models/stitching_retargeting_module.pth"))

    def _prepare(self, crops):
        x = np.stack([cv2.cvtColor(cv2.resize(c, (256, 256), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
                      for c in crops]).astype(np.float32) / 255
        return torch.from_numpy(x).permute(0, 3, 1, 2).to(self.m.device)

    def motion(self, crops, bs=16):
        """T x 69 array: pitch, yaw, roll, tx, ty, scale, then 21 x 3 expression values."""
        out = []
        for i in range(0, len(crops), bs):
            k = self.m.get_kp_info(self._prepare(crops[i:i + bs]))
            out.append(torch.cat([k["pitch"], k["yaw"], k["roll"], k["t"][:, :2], k["scale"], k["exp"].flatten(1)], 1).cpu().numpy())
        return np.concatenate(out)

    def source(self, ref_crop):
        x = self._prepare([ref_crop])
        k = self.m.get_kp_info(x)
        return self.m.extract_feature_3d(x), k["kp"], self.m.transform_keypoint(k)

    def keypoints(self, kp, mo):
        t = torch.as_tensor(np.asarray(mo), dtype=torch.float32, device=self.m.device)
        n = len(t)
        return self.m.transform_keypoint(dict(kp=kp.expand(n, -1, -1), pitch=t[:, 0:1], yaw=t[:, 1:2], roll=t[:, 2:3],
                                              t=torch.cat([t[:, 3:5], 0 * t[:, :1]], 1), scale=t[:, 5:6], exp=t[:, 6:].reshape(n, 21, 3)))

    def render(self, src, motion, size, bs=8, stitch=True):
        """Yield size x size BGR frames for each motion row."""
        feat, kp, xs = src
        for i in range(0, len(motion), bs):
            xd = self.keypoints(kp, motion[i:i + bs])
            n = len(xd)
            if stitch:
                with torch.no_grad():
                    xd = self.m.stitching(xs.expand(n, -1, -1), xd)
            out = self.m.warp_decode(feat.expand(n, -1, -1, -1, -1), xs.expand(n, -1, -1), xd)["out"]
            for im in self.m.parse_output(out):
                yield cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2BGR), (size, size), interpolation=cv2.INTER_AREA)

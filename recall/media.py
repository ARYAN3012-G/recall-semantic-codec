"""Thin FFmpeg / OpenCV helpers."""
import subprocess
import cv2
import imageio_ffmpeg
import numpy as np

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def ffmpeg(*args, data=None):
    p = subprocess.run([FFMPEG, "-y", "-v", "error", *([] if data is not None else ["-nostdin"]), *map(str, args)],
                       input=data, capture_output=True)
    if p.returncode:
        raise RuntimeError("ffmpeg failed: " + p.stderr.decode(errors="replace")[-800:])
    return p.stdout


def probe(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    return cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))


def frames(path):
    """Yield BGR frames in order."""
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, f = cap.read()
        if not ok:
            return
        yield f


def audio(path, rate=16000):
    raw = ffmpeg("-i", path, "-vn", "-ac", 1, "-ar", rate, "-f", "s16le", "-")
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


class VideoWriter:
    """Pipe BGR frames to H.264 and mux an audio file."""

    def __init__(self, path, size, fps, audio_path=None, crf=16):
        a = ["-i", str(audio_path), "-c:a", "aac", "-b:a", "96k"] if audio_path else []
        self.p = subprocess.Popen([FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                                   f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", *a,
                                   "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int+bicubic,format=yuv420p", "-colorspace", "bt709",
                                   "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264",
                                   "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", str(path)],
                                  stdin=subprocess.PIPE)

    def write(self, frame):
        self.p.stdin.write(frame.tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError("ffmpeg could not write the video")

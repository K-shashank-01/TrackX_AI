"""Optional synthetic WebRTC -> MediaMTX -> PyAV loopback check (no physical camera)."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import threading
import time

from fastapi.testclient import TestClient

from backend import live_gateway as gateway
from backend.live_source import LiveSource
from streaming.run_mediamtx import render


def main():
    binary = Path(sys.argv[1]).resolve(strict=True)
    os.environ.update(TRACKX_LAN_IP="192.168.1.2", TRACKX_READ_PASSWORD=secrets.token_hex(32),
                      TRACKX_PUBLISH_PASSWORD=secrets.token_hex(32))
    config = render(os.environ).replace("192.168.1.2", "127.0.0.1")
    gateway._origin = "https://127.0.0.1:8443"
    gateway.enabled = lambda: True
    phone = TestClient(gateway.phone, base_url=gateway._origin)

    class Bridge(BaseHTTPRequestHandler):
        # Emulate the phone's HTTPS request in-process using synthetic video.
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            result = phone.post("/whip", content=body, headers={
                "Content-Type": "application/sdp", "Authorization": self.headers["Authorization"]})
            self.send_response(result.status_code)
            self.send_header("Content-Type", "application/sdp")
            self.send_header("Location", "/whip")
            self.send_header("Content-Length", str(len(result.content)))
            self.end_headers()
            self.wfile.write(result.content)

    with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Bridge) as server:
        path = Path(tmp) / "mediamtx.yml"
        path.write_text(config, encoding="ascii")
        env = {k:v for k,v in os.environ.items() if not k.upper().startswith(("MTX_", "RTSP_", "TRACKX_"))}
        relay = subprocess.Popen([str(binary), str(path)], cwd=tmp, env=env)
        senders = []
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            time.sleep(1)
            if relay.poll() is not None:
                raise SystemExit("MediaMTX failed to start")
            for camera in gateway.CAMERAS:
                slot = gateway._slots[camera]
                slot.code = secrets.token_urlsafe(32)
                slot.code_until = time.monotonic() + 30
                token = phone.post("/pair", json={"code":slot.code}).json()["token"]
                senders.append(subprocess.Popen([
                    "ffmpeg", "-nostdin", "-loglevel", "error", "-re", "-f", "lavfi",
                    "-i", "testsrc2=size=320x240:rate=15", "-t", "20", "-an", "-c:v", "libx264",
                    "-preset", "ultrafast", "-tune", "zerolatency", "-g", "15", "-f", "whip",
                    "-authorization", token, f"http://127.0.0.1:{server.server_port}/whip"], env=env))
            time.sleep(3)
            source = LiveSource({key:gateway.rtsp_url(key) for key in gateway.CAMERAS})
            stop = threading.Event()
            timeout = threading.Timer(12, stop.set)
            timeout.start()
            seen = set()
            try:
                for batch in source.batches(stop):
                    for frame in batch:
                        if frame.camera not in seen:
                            print(frame.camera, frame.image.shape)
                            seen.add(frame.camera)
                    if len(seen) == len(gateway.CAMERAS):
                        break
            finally:
                timeout.cancel()
                source.close()
            if set(gateway.CAMERAS) != seen:
                raise SystemExit("Not all feeds reached the batch scheduler")
            for camera in gateway.CAMERAS:
                gateway.revoke(gateway.Camera(camera=camera))
        finally:
            server.shutdown()
            for child in senders + [relay]:
                if child.poll() is None:
                    child.terminate()
                child.wait(timeout=5)


if __name__ == "__main__":
    main()

"""One Windows console owns newly launched TrackX services."""
import argparse
from contextlib import ExitStack
from http.client import HTTPConnection, HTTPException
import importlib.util
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import time

from streaming.run_mediamtx import render

ROOT = Path(__file__).resolve().parents[1]
LOCAL = "127.0.0.1"
VITE = ROOT / "frontend/node_modules/vite/bin/vite.js"


def desktop():
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                        r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as key:
        return Path(os.path.expandvars(winreg.QueryValueEx(key, "Desktop")[0]))


def clean(env):
    return {k: v for k, v in env.items() if not k.upper().startswith(("TRACKX_", "MTX_", "RTSP_"))}


def listening(port):
    with socket.socket() as s:
        s.settimeout(.5)
        return s.connect_ex((LOCAL, port)) == 0


def ready(port, path, marker):
    connection = HTTPConnection(LOCAL, port, timeout=2)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        if response.status != 200:
            return False
        body = response.read(16384 if port == 5173 else None)
        if port == 5173:
            return b"/src/main.tsx" in body and b"Track" in body
        data = json.loads(body)
        return data.get("enabled") is True if marker == "enabled" else marker in data
    except (ValueError, OSError, HTTPException, AttributeError, TypeError):
        return False
    finally:
        connection.close()


def existing(port, path, marker):
    if not listening(port):
        return False
    if not ready(port, path, marker):
        raise RuntimeError(f"Port {port} is occupied. Close the conflicting service and retry.")
    print(f"Reusing existing TrackX service on {port}.")
    return True


def live_config():
    folder = Path(os.getenv("TRACKX_LIVE_DIR") or desktop() / "TrackX-Live").resolve()
    media = folder / "mediamtx.exe"
    cert = Path(os.getenv("TRACKX_CERT") or folder / "tls/server.pem").resolve()
    key = Path(os.getenv("TRACKX_KEY") or folder / "tls/server-key.pem").resolve()
    for path in (media, cert, key, ROOT / "camera-client/index.html"):
        if not path.is_file():
            raise RuntimeError(f"Missing {path}")
    for name in ("httpx", "av"):
        if not importlib.util.find_spec(name):
            raise RuntimeError(f"Missing dependency {name}")
    ip = os.getenv("TRACKX_LAN_IP", "172.20.10.4")
    settings = dict(TRACKX_LAN_IP=ip, TRACKX_CERT=str(cert), TRACKX_KEY=str(key),
                    TRACKX_PUBLISH_PASSWORD=secrets.token_hex(32),
                    TRACKX_READ_PASSWORD=secrets.token_hex(32))
    config = render(settings)
    certificate = ssl._ssl._test_decode_cert(str(cert))
    if ("IP Address", ip) not in certificate.get("subjectAltName", ()):
        raise RuntimeError("The certificate does not cover the configured IP address.")
    if not ssl.cert_time_to_seconds(certificate["notBefore"]) <= time.time() < ssl.cert_time_to_seconds(certificate["notAfter"]):
        raise RuntimeError("The server certificate is outside its validity period.")
    ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(cert, key, password="")
    for host, port in ((ip, 8443), (ip, 8189), (LOCAL, 8554), (LOCAL, 8889)):
        with socket.socket(type=socket.SOCK_DGRAM if port == 8189 else socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
            except OSError as exc:
                raise RuntimeError(f"Check network address and port {host}:{port}.") from exc
    return media, settings, config


def stop(process):
    if process.poll() is None:
        process.terminate()
    process.wait(timeout=10)


def launch(stack, command, env, cwd, probe, name):
    print(f"Starting {name}...", flush=True)
    process = subprocess.Popen(command, cwd=cwd, env=env)
    stack.callback(stop, process)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline and process.poll() is None:
        if probe():
            return process
        time.sleep(.4)
    raise RuntimeError(f"{name} failed to start. See console output above.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check prerequisites without starting services")
    parser.add_argument("--recorded", action="store_true", help="Do not launch live services")
    args = parser.parse_args()
    backend = existing(8000, "/api/playback", "run_id")
    recordings = os.getenv("TRACKX_RECORDINGS_DIR")
    if recordings and backend:
        raise RuntimeError("Stop the existing TrackX backend before selecting a recordings folder.")
    if recordings and not (Path(recordings).is_absolute() and Path(recordings).is_dir()):
        raise RuntimeError("TRACKX_RECORDINGS_DIR must be an existing absolute folder path.")
    frontend = existing(5173, "/", None)
    node = shutil.which("node.exe")
    if not frontend and (not node or not VITE.is_file()):
        raise RuntimeError("Node or Vite missing. See frontend setup in README.md.")
    env = clean(os.environ)
    children = []
    with ExitStack() as stack:
        settings = {}
        if not backend and not args.recorded:
            try:
                media, live, config = live_config()
                print("Live prerequisites found.")
                if not args.check:
                    with ExitStack() as relay:
                        folder = Path(relay.enter_context(tempfile.TemporaryDirectory(prefix="trackx-")))
                        path = folder / "mediamtx.yml"
                        path.write_text(config, encoding="ascii")
                        children.append(launch(relay, [media, path], env, folder,
                                               lambda: listening(8554) and listening(8889), "MediaMTX"))
                        stack.enter_context(relay.pop_all())
                        settings = live
            except (ValueError, OSError, RuntimeError) as exc:
                print(f"Recorded and calibration only. {exc}")
        if args.check:
            print("Launcher checks complete. No services started.")
            return
        if not backend:
            if recordings:
                settings["TRACKX_RECORDINGS_DIR"] = recordings
            command = [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", LOCAL, "--port", "8000"]
            children.append(launch(stack, command, dict(env, **settings, BOXMOT_REID_ORT_BUCKETS="1,2,4"),
                                   ROOT, lambda: ready(8000, "/api/playback", "run_id"), "backend"))
        deadline = time.monotonic() + (10 if settings else 0)
        while not ready(8000, "/api/live/config", "enabled"):
            if time.monotonic() >= deadline:
                print("Phone gateway unavailable. Recorded playback and calibration remain available.")
                if settings:
                    stop(children.pop(0))
                break
            time.sleep(.3)
        else:
            print("Phone gateway ready. Pair phones and start tracking in Live.")
        if not frontend:
            children.append(launch(stack, [node, VITE, "--host", LOCAL, "--port", "5173", "--strictPort"],
                                   env, ROOT / "frontend", lambda: ready(5173, "/", None), "dashboard"))
        url = "http://127.0.0.1:5173"
        print(f"Open {url}", flush=True)
        os.startfile(url)
        if children:
            print("Keep this console open. Press Ctrl+C here to stop newly started services.", flush=True)
            try:
                while all(child.poll() is None for child in children):
                    time.sleep(1)
            except KeyboardInterrupt:
                # Ctrl+C reaches all foreground children. Give Uvicorn time to revoke sessions.
                for child in reversed(children):
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                return
            raise RuntimeError("A TrackX service stopped unexpectedly. Restart the launcher.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"TrackX startup failed. {error}")

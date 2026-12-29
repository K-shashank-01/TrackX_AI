# TrackX Camera on a private Wi-Fi network

The unified launcher enables the gateway when configured. Publishing requires pairing and camera permission. The recorded launcher works without the gateway. Keep the laptop on a trusted private network. Use a single backend process and one MediaMTX process per laptop.

## Prepare once

1. Reserve the laptop's private IPv4 address on the router. The phones must reach that address directly. Disable client isolation only on the dedicated camera network. Do not forward ports to the internet.
2. Obtain a TLS server certificate with that IPv4 address as an **IP subject alternative name**, plus its matching unencrypted PEM private key. Use your organization's trusted CA or a controlled local CA. Securely provision only the CA's public certificate on each phone and verify trust. Keep the CA key offline. Store the laptop key outside the repository and synced folders, restricted to the operator. Never bypass a certificate warning. The [browser camera API](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia) requires a secure context.
3. Use the official Windows AMD64 [MediaMTX release](https://github.com/bluenviron/mediamtx/releases/tag/v1.23.0). This template targets the [v1.23.0 configuration schema](https://mediamtx.org/docs/references/configuration-file). Verify the downloaded release before running it. Keep the extracted binary outside the repository. Do not start the binary with its stock config.
4. Check the dependencies in `backend/requirements-live.txt`. Use a separate environment for missing dependencies if preserving the existing one. Install the frontend lockfile dependencies if needed.
5. In Windows Firewall, restrict inbound TCP 8443 (gateway) and UDP 8189 (WebRTC media) to the designated phones on the private profile. Keep TCP 5173, 8000, 8554 and 8889 local. Decline broad inbound app rules. Use only a trusted laptop account and trusted local applications. Dashboard access relies on the laptop's local user boundary and browser origin checks.

## Start

Double-click **Start-TrackX.cmd** from the project folder. The launcher uses the configured Python environment under `%LOCALAPPDATA%\TrackX-AI\venv311` and the installed frontend dependencies. It checks the certificate, address, required files and ports. If live setup is unavailable, Recorded and Calibration remain usable. Read the console for the reason. Stop previously started services before retrying with changed settings.

On this laptop, the default configuration looks for `mediamtx.exe`, `tls/server.pem` and `tls/server-key.pem` under the Windows Desktop folder's `TrackX-Live` directory, with IP `172.20.10.4`. Keep keys outside synced directories. To use a different private folder and network address, set these variables before launching in PowerShell. Adjust the example values to match your installation and certificate.

```powershell
$env:TRACKX_LIVE_DIR = "$env:LOCALAPPDATA\TrackX-AI\live"
$env:TRACKX_LAN_IP = "192.168.1.20"
.\Start-TrackX.cmd --check
.\Start-TrackX.cmd
```

Use `TRACKX_CERT` and `TRACKX_KEY` to override individual TLS paths. The launcher creates temporary relay credentials and opens [the dashboard](http://127.0.0.1:5173). Keep its console open. To run without starting the gateway, use `.\Start-TrackX.cmd --recorded`. Existing TrackX servers are reused, so stop an earlier live session first if you need a recorded-only setup.

## Operate and verify

For PowerShell or other API clients, posting `{}` to `/api/live/start` starts Camera 1 and Camera 2. The dashboard sends its selected `camera_count` explicitly. A separate API request cannot read the browser's saved preference.

In **Live**, set **Live cameras** to 1, 2 or 3 before starting tracking. The default is two and the browser remembers your choice. With two selected, pair Camera 1 and Camera 2. Only those two readers and trackers start. To change the count, stop tracking first. Stop streaming on unused phones separately, since reducing the count leaves existing publishers connected.

- Generate a QR code for one camera. Treat it like a password. It is valid once for two minutes. Generating another code immediately revokes that slot's previous publisher. The fragment stays out of HTTP access logs.
- Scan on the phone, verify HTTPS trust, grant camera access and start streaming. Keep the page foregrounded. Check the correct slot and a moving image before adding two more phones. Verify other LAN devices cannot reach dashboard or relay control ports.
- The HTTPS gateway sends the completed [WHIP offer](https://www.rfc-editor.org/rfc/rfc9725.html) to local MediaMTX, using a fixed path selected by the token. WebRTC media travels directly to MediaMTX. The AI receives RTSP over loopback TCP with [read-only permissions](https://mediamtx.org/docs/features/authentication). Recording is disabled.
- Each camera token lasts eight hours in page memory. Reloading requires a new QR. Interrupt Wi-Fi briefly to test reconnection. Revoke a camera and confirm the stream stops while other cameras continue. Stopping AI processing alone leaves publishers running.
- Revoke all slots and stop phone capture before quitting. Press Ctrl+C in the launcher console to stop the services it started. Close separately started servers in their own consoles. If teardown fails or the backend crashes, **stop MediaMTX** to terminate any surviving media sessions. Restart both with new credentials.
- If pairing succeeds but no video arrives, check the gateway logs, matching MediaMTX version, UDP reachability, phone codec support, and Wi-Fi isolation. This LAN setup uses no public STUN or TURN service. It requires a direct network path.

## Tracking and calibration

Select **Live cameras**, pair a phone, then choose **Start live tracking**. The first load of CUDA and the three OSNet sessions may take tens of seconds. Choose a person on a clear frame. The existing manual reference and match controls remain available. Stop the active tracking session before changing modes.

Mount each phone in a fixed orientation. Open **Calibration**, choose a camera and select **Use dashboard frame**. Follow the [floor plan workflow](../README.md#import-your-own-floor-plan). Return to **Live** and choose **Import map** while tracking is active. Revalidate after reconnects. Repeat calibration after movement, rotation, zoom or lens changes. The software cannot reliably detect physical movement. Live calibration is session-only.

## Processing design

- Each RTSP reader owns its PyAV container, retries with exponential backoff and retains only the latest decoded BGR frame. The scheduler discards samples older than 250 ms at dispatch and waits up to 12 ms for nearby arrivals. The default cap is 10 processed frames per second per camera. Drops are expected at 15 FPS input. The frozen warning uses an unchanged pixel sample for three seconds and may also flag a static scene.
- The shared playback controller batches YOLO detections and assigns outputs to individual BoT-SORT trackers. Recorded playback retains presentation-time ordering. Live appearance sampling counts processed frames so dropped frames cannot indefinitely skip ReID. Reconnection invalidates the old local track IDs and calibration while preserving selected references.
- Stream PTS and laptop arrival time are distinct. Neither establishes a common capture clock. Live cross-camera automatic confirmation and fusion stay disabled until offset and drift can be measured with shared visible events. Verify handoffs manually.
- Select a clear person in Camera 1. Blue means tracked. Green suggests a possible match. For Camera 2, click the correct box (even if orange) only after visually checking the person. Confirmation keeps that angle for the current camera stream. Use **Add verified view** on a clear, distinct angle to share it across cameras for this target. Reconnecting resets the camera-specific angle.
- For a short same-camera occlusion, automatic recovery of a changed track ID needs three strong observations with reachable foot positions inside a validated calibration area. Outside that area or after a longer absence, check the search reason under the feed and confirm manually. OSNet similarity is a comparison score, not a probability.
- The laptop dashboard polls the existing JPEG and metadata snapshots together to keep clickable observations aligned. This costs CPU and bandwidth. A future independent WebRTC preview requires verified frame-to-observation alignment before it can support selection.
- The reader accepts RTSP sources. Future CCTV provisioning should supply trusted operator-configured URLs to LiveSource through a server-side registry. Phone and dashboard requests cannot set arbitrary reader URLs.

## Repeatable checks

Run from the repository root using the configured Python environment. Stop other relay instances before the loopback test. It requires FFmpeg with the WHIP muxer. It starts three synthetic H.264 publishers and temporary local services, uses an in-process HTTPS test client, and checks concurrent decoding and revocation.

```powershell
$python = "$env:LOCALAPPDATA\TrackX-AI\venv311\Scripts\python.exe"
$media = Join-Path ([Environment]::GetFolderPath("Desktop")) "TrackX-Live\mediamtx.exe"
& $python -m unittest discover -s backend -t .
& $python -m unittest discover -s ai_engine/tests
& $python -m tools.check_live_relay $media
& $python -m tools.benchmark_live --seconds 15
```

The GPU benchmark requires the three local sample MP4s, YOLO11n and OSNet. It resizes frames to 720p and paces each input at 15 FPS. A 15-second RTX 4060 Laptop run after first-batch warmup produced 8.95 FPS per camera, 135 batches of three and 125/157 ms median/p95 from decoded arrival to batch completion. Drop totals include startup. This run excluded a selected target, physical capture, network transport and dashboard display.

Before deployment, repeat with one phone and then three for a full operating session. Film a shared millisecond timer and compare it with the display to measure end-to-end delay. Check p95 against the 500 ms target, monitor GPU memory, interrupt Wi-Fi and revoke individual phones. Use annotated occlusions and handoffs to compare ID switches, false matches, reacquisition time and position error. Compare FP16, TensorRT, larger detectors and hardware decoding on the same inputs before changing defaults. Review dependency and model licenses before distribution.

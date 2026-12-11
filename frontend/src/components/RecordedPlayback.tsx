import { useCallback, useEffect, useRef, useState } from "react";
import {
  isSelectedTrack,
  likelyMatchesForSelected,
  linkSelectedTracks,
  shouldApplyPositionResponse,
} from "../services/playbackSelection";
import { cameraMediaTime, sharedTimelineDuration } from "../services/replayClock";

const API = "http://127.0.0.1:8000";
const cameras = Array.from({ length: 5 }, (_, index) => `CAM_0${index + 1}`);

interface Sample {
  time: number;
  local_track_id: number;
  bbox: number[];
  confidence: number;
}

interface Candidate {
  source_camera_id: string;
  source_local_track_id: number;
  target_camera_id: string;
  target_local_track_id: number;
  similarity: number;
  similarity_p90?: number;
  auto_eligible?: boolean;
}

interface Analysis {
  interval: number;
  cameras: Record<string, { fps: number; width: number; height: number; samples: Sample[] }>;
  candidates: Candidate[];
}

interface Position {
  global_track_id: string;
  camera_id: string;
  x: number | null;
  y: number | null;
  tracking_status: string;
  room?: string | null;
}

const trackKey = (camera: string, id: number) => `${camera}:${id}`;

function formatTime(seconds: number): string {
  const minutes = Math.floor(seconds / 60);
  const remaining = seconds % 60;
  return `${String(minutes).padStart(2, "0")}:${remaining.toFixed(1).padStart(4, "0")}`;
}

export function RecordedPlayback() {
  const videos = useRef<(HTMLVideoElement | null)[]>([]);
  const playbackTimeRef = useRef(0);
  const requestGeneration = useRef(0);
  const nextParticipantNumber = useRef(1);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [analysisStatus, setAnalysisStatus] = useState<"loading" | "ready" | "error">("loading");
  const [recordingAvailability, setRecordingAvailability] = useState<Record<string, boolean>>({});
  const [recordingManifestStatus, setRecordingManifestStatus] = useState<"loading" | "ready" | "error">("loading");
  const [analysisConfirmed, setAnalysisConfirmed] = useState<Record<string, boolean>>({});
  const [uploadingCamera, setUploadingCamera] = useState<string | null>(null);
  const [offsets, setOffsets] = useState(Array(cameras.length).fill(0) as number[]);
  const [mediaDurations, setMediaDurations] = useState(Array(cameras.length).fill(0) as number[]);
  const [videoRetryKey, setVideoRetryKey] = useState(0);
  const [cameraErrors, setCameraErrors] = useState<Record<string, string>>({});
  const [links, setLinks] = useState<Record<string, string>>({});
  const [likelyLinks, setLikelyLinks] = useState<Record<string, string>>({});
  const [selectedTrack, setSelectedTrack] = useState<string | null>(null);
  const [selectedRecordId, setSelectedRecordId] = useState<string | null>(null);
  const [samples, setSamples] = useState<Record<string, Sample[]>>({});
  const [message, setMessage] = useState("Loading recorded replay data.");
  const [mapStatus, setMapStatus] = useState("Select a person in Camera 1 to begin assisted replay.");
  const [playing, setPlaying] = useState(false);
  const [playbackTime, setPlaybackTime] = useState(0);
  const [manualSource, setManualSource] = useState("");
  const [manualTarget, setManualTarget] = useState("");

  const origin = Math.min(...offsets);
  const duration = sharedTimelineDuration(offsets, mediaDurations);

  const clearMapHistory = useCallback(() => {
    requestGeneration.current += 1;
    window.dispatchEvent(new CustomEvent("recorded-tracking-reset"));
  }, []);

  const loadRecordingManifest = useCallback(async () => {
    try {
      const response = await fetch(`${API}/api/recordings/manifest`);
      if (!response.ok) {
        throw new Error(`Recording list request failed (${response.status}).`);
      }
      const payload: { recordings: { camera_id: string; available: boolean }[] } = await response.json();
      setRecordingAvailability(
        Object.fromEntries(payload.recordings.map(({ camera_id, available }) => [camera_id, available])),
      );
      setRecordingManifestStatus("ready");
    } catch (error) {
      setRecordingManifestStatus("error");
      setMessage(error instanceof Error ? error.message : "Unable to load recording list.");
    }
  }, []);

  const uploadRecording = async (camera: string, file: File) => {
    if (!file.name.toLowerCase().endsWith(".mp4") || (file.type && file.type !== "video/mp4")) {
      setMessage("Choose an MP4 video for this camera.");
      return;
    }

    setUploadingCamera(camera);
    setCameraErrors((current) => {
      const next = { ...current };
      delete next[camera];
      return next;
    });
    try {
      const response = await fetch(`${API}/api/recordings/${camera}`, {
        method: "PUT",
        headers: { "Content-Type": "video/mp4" },
        body: file,
      });
      if (!response.ok) {
        const payload: { detail?: string } = await response.json();
        throw new Error(payload.detail || `Video upload failed (${response.status}).`);
      }
      setRecordingAvailability((current) => ({ ...current, [camera]: true }));
      setAnalysisConfirmed((current) => ({ ...current, [camera]: false }));
      setMediaDurations((current) => current.map((duration, index) => (
        cameras[index] === camera ? 0 : duration
      )));
      setVideoRetryKey((key) => key + 1);
      setMessage(`${file.name} uploaded locally for ${camera}.`);
    } catch (error) {
      const detail = error instanceof Error ? error.message : "Video upload failed.";
      setCameraErrors((current) => ({ ...current, [camera]: detail }));
      setMessage(`Could not upload video for ${camera}: ${detail}`);
    } finally {
      setUploadingCamera(null);
    }
  };

  const loadAnalysis = useCallback(async () => {
    setAnalysisStatus("loading");
    try {
      const response = await fetch(`${API}/api/recordings/analysis`);
      if (!response.ok) {
        throw new Error(`Replay data request failed (${response.status}).`);
      }
      const data: Analysis = await response.json();
      setAnalysis(data);
      setAnalysisStatus("ready");
      setMessage("Replay data loaded. Check each camera's recording status before playing.");
    } catch (error) {
      setAnalysis(null);
      setAnalysisStatus("error");
      setMessage(error instanceof Error ? error.message : "Unable to load replay data.");
    }
  }, []);

  useEffect(() => {
    void loadAnalysis();
  }, [loadAnalysis]);

  useEffect(() => {
    void loadRecordingManifest();
  }, [loadRecordingManifest]);

  const pause = () => {
    setPlaying(false);
    videos.current.forEach((video) => video?.pause());
  };

  const syncVideosAt = useCallback((elapsed: number, shouldPlay: boolean) => {
    const sharedOrigin = Math.min(...offsets);
    videos.current.forEach((video, index) => {
      if (!video) return;
      const targetTime = cameraMediaTime(elapsed, offsets[index], sharedOrigin);
      if (targetTime < 0) {
        video.pause();
        if (video.readyState >= HTMLMediaElement.HAVE_METADATA && video.currentTime !== 0) {
          video.currentTime = 0;
        }
        return;
      }

      const mediaDuration = video.duration;
      const hasDuration = Number.isFinite(mediaDuration) && mediaDuration > 0;
      const clampedTime = hasDuration ? Math.min(targetTime, mediaDuration) : targetTime;
      if (
        video.readyState >= HTMLMediaElement.HAVE_METADATA &&
        Math.abs(video.currentTime - clampedTime) > 0.25
      ) {
        video.currentTime = clampedTime;
      }
      if (shouldPlay && (!hasDuration || targetTime < mediaDuration)) {
        if (video.paused && !video.error) {
          void video.play().catch(() => {
            setCameraErrors((current) => ({
              ...current,
              [cameras[index]]: "Playback was blocked by the browser.",
            }));
          });
        }
      } else {
        video.pause();
      }
    });
  }, [offsets]);

  useEffect(() => {
    if (!playing) return;
    let previousTick = performance.now();
    const timer = window.setInterval(() => {
      const now = performance.now();
      const nextTime = playbackTimeRef.current + (now - previousTick) / 1000;
      previousTick = now;
      if (duration > 0 && nextTime >= duration) {
        playbackTimeRef.current = duration;
        setPlaybackTime(duration);
        syncVideosAt(duration, false);
        setPlaying(false);
        return;
      }
      playbackTimeRef.current = nextTime;
      setPlaybackTime(nextTime);
      syncVideosAt(nextTime, true);
    }, 100);
    return () => window.clearInterval(timer);
  }, [duration, playing, syncVideosAt]);

  useEffect(() => {
    if (!analysis) return;
    let cancelled = false;
    let requestSequence = 0;
    let lastApplied = 0;

    const tick = async () => {
      const current: Record<string, Sample[]> = {};
      const observations: { camera_id: string; bbox_xyxy: number[]; global_track_id: string }[] = [];
      cameras.forEach((camera, index) => {
        const video = videos.current[index];
        const data = analysis.cameras[camera];
        if (!video || !data || video.ended) return;
        const tolerance = analysis.interval / data.fps;
        const nearestTime = Math.round(video.currentTime / tolerance) * tolerance;
        current[camera] = data.samples.filter(
          (sample) => Math.abs(sample.time - nearestTime) < tolerance / 3,
        );
        current[camera].forEach((sample) => {
          const key = trackKey(camera, sample.local_track_id);
          if (selectedTrack && selectedRecordId && analysisConfirmed[camera] && isSelectedTrack(selectedTrack, links, key)) {
            observations.push({
              camera_id: camera,
              bbox_xyxy: sample.bbox,
              global_track_id: selectedRecordId,
            });
          }
        });
      });
      setSamples(current);
      if (!selectedTrack || !selectedRecordId) {
        setMapStatus("Select a person in Camera 1 to begin assisted replay.");
        return;
      }
      const sequence = ++requestSequence;
      const generation = requestGeneration.current;
      try {
        const response = await fetch(`${API}/api/recordings/positions`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(observations),
        });
        if (!response.ok) {
          throw new Error(`Map position request failed (${response.status}).`);
        }
        const positions: Position[] = await response.json();
        if (
          !cancelled &&
          generation === requestGeneration.current &&
          shouldApplyPositionResponse(sequence, lastApplied)
        ) {
          lastApplied = sequence;
          window.dispatchEvent(new CustomEvent("recorded-tracking-positions", {
            detail: {
              positions,
              observedIds: [...new Set(observations.map((observation) => observation.global_track_id))],
              playbackTime: playbackTimeRef.current,
            },
          }));
          setMapStatus(
            !selectedTrack
              ? "Select a person in Camera 1 to begin assisted replay."
              : positions.length
                ? `Map: ${selectedRecordId} located by ${positions[0].camera_id}; identity is assisted.`
                : observations.length
                  ? `No calibrated map position for ${selectedRecordId} at ${formatTime(playbackTimeRef.current)}.`
                  : `No current observation for ${selectedRecordId}; selection is retained.`,
          );
        }
      } catch (error) {
        if (!cancelled) {
          const detail = error instanceof Error ? error.message : "Unknown map service error.";
          setMessage(`Cannot update replay positions: ${detail}`);
          setMapStatus("Map position service unavailable.");
        }
      }
    };

    void tick();
    const timer = window.setInterval(() => void tick(), 100);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [analysis, analysisConfirmed, links, selectedRecordId, selectedTrack]);

  const seek = (value: number) => {
    pause();
    const nextTime = Math.max(0, Math.min(duration, value));
    playbackTimeRef.current = nextTime;
    setPlaybackTime(nextTime);
    syncVideosAt(nextTime, false);
    clearMapHistory();
    setMessage(`Seeked to ${formatTime(nextTime)}. Trails and prior positions were cleared.`);
  };

  const play = () => {
    if (duration <= 0) {
      setMessage("No playable recording metadata is available. Check the camera recording errors.");
      return;
    }
    let startTime = playbackTimeRef.current;
    if (startTime >= duration) {
      startTime = 0;
      playbackTimeRef.current = 0;
      setPlaybackTime(0);
      clearMapHistory();
    }
    syncVideosAt(startTime, true);
    setPlaying(true);
    setMessage("Assisted replay is running. Verify identity matches in the camera panels.");
  };

  const reset = () => {
    pause();
    playbackTimeRef.current = 0;
    setPlaybackTime(0);
    videos.current.forEach((video) => {
      if (video && video.readyState >= HTMLMediaElement.HAVE_METADATA) video.currentTime = 0;
    });
    setSelectedTrack(null);
    setSelectedRecordId(null);
    setLinks({});
    setLikelyLinks({});
    setSamples({});
    setManualSource("");
    setManualTarget("");
    nextParticipantNumber.current = 1;
    clearMapHistory();
    setMapStatus("Select a person in Camera 1 to begin assisted replay.");
    setMessage("Replay reset. Participant selection and trails were cleared.");
  };

  const updateOffset = (index: number, value: number) => {
    pause();
    setOffsets((current) => current.map((offset, itemIndex) => itemIndex === index ? value : offset));
    playbackTimeRef.current = 0;
    setPlaybackTime(0);
    videos.current.forEach((video) => {
      if (video && video.readyState >= HTMLMediaElement.HAVE_METADATA) video.currentTime = 0;
    });
    clearMapHistory();
    setMessage("Recording offsets changed. Replay clock and trails were reset.");
  };

  const retryCameraSources = () => {
    pause();
    playbackTimeRef.current = 0;
    setPlaybackTime(0);
    setCameraErrors({});
    setMediaDurations(Array(cameras.length).fill(0));
    void loadRecordingManifest();
    setVideoRetryKey((key) => key + 1);
    clearMapHistory();
    setMessage("Reloaded camera sources. Waiting for each recording status.");
  };

  const selectBox = (camera: string, sample: Sample) => {
    const key = trackKey(camera, sample.local_track_id);
    if (camera === "CAM_01") {
      const recordId = `P${String(nextParticipantNumber.current).padStart(3, "0")}`;
      nextParticipantNumber.current += 1;
      setSelectedTrack(key);
      setSelectedRecordId(recordId);
      const likely = likelyMatchesForSelected(key, analysis?.candidates || []);
      setLinks(likely);
      setLikelyLinks(likely);
      clearMapHistory();
      setMapStatus(`${recordId} selected. Its identity across cameras is assisted, not autonomous.`);
      setMessage(`Selected ${recordId}. Review and confirm any likely appearance matches.`);
    } else if (selectedTrack) {
      const [sourceCamera, sourceId] = selectedTrack.split(":");
      confirm({
        source_camera_id: sourceCamera,
        source_local_track_id: Number(sourceId),
        target_camera_id: camera,
        target_local_track_id: sample.local_track_id,
        similarity: 0,
      });
    } else {
      setMessage("Select a person in Camera 1 first.");
    }
  };

  const confirm = (candidate: Candidate) => {
    const source = trackKey(candidate.source_camera_id, candidate.source_local_track_id);
    const target = trackKey(candidate.target_camera_id, candidate.target_local_track_id);
    const updated = linkSelectedTracks(selectedTrack, links, source, target);
    if (!updated) {
      setMessage("First select the person in Camera 1, then link that person's tracks.");
      return;
    }
    setLinks(updated);
    setLikelyLinks((current) => {
      const next = { ...current };
      delete next[source];
      delete next[target];
      return next;
    });
    clearMapHistory();
    setMessage(`Tracks linked to ${selectedRecordId}. Verify the identity in the recordings.`);
  };

  const confirmManual = () => {
    const [sourceCamera, sourceId] = manualSource.split(":");
    const [targetCamera, targetId] = manualTarget.split(":");
    if (!sourceCamera || !targetCamera || sourceCamera === targetCamera || !sourceId || !targetId) {
      setMessage("Choose two tracks from different cameras.");
      return;
    }
    confirm({
      source_camera_id: sourceCamera,
      source_local_track_id: Number(sourceId),
      target_camera_id: targetCamera,
      target_local_track_id: Number(targetId),
      similarity: 0,
    });
  };

  return (
    <section className="events-panel replay-panel">
      <div className="section-heading">
        <div>
          <h3>Recorded Camera Replay</h3>
          <p>Five camera slots share one offset-aware media clock. Missing sources stay visibly unavailable.</p>
        </div>
        <span className="replay-mode-badge">ASSISTED REPLAY</span>
      </div>
      <p className="replay-disclosure">
        Cross-camera identity is assisted: appearance matches are tentative until reviewed. Camera-local track IDs are not participant identities.
      </p>

      {analysisStatus === "error" && (
        <div className="replay-error" role="alert">
          {message}
          <button type="button" onClick={() => void loadAnalysis()}>Retry replay data</button>
        </div>
      )}

      <div className="recording-grid">
        {cameras.map((camera, index) => {
          const data = analysis?.cameras[camera];
          const currentSamples = samples[camera] || [];
          const cameraError = cameraErrors[camera];
          return (
            <article className="recording-camera-card" key={camera}>
              <div className="recording-camera-heading">
                <strong>{camera}</strong>
                <span className={cameraError ? "camera-state camera-state--error" : "camera-state"}>
                  {cameraError
                    ? "ERROR"
                    : recordingAvailability[camera]
                      ? data && analysisConfirmed[camera] ? "ANALYSIS MATCHED" : data ? "VERIFY ANALYSIS" : "VIDEO ONLY"
                      : "VIDEO MISSING"}
                </span>
              </div>
              {recordingAvailability[camera] ? (
                <div className="camera-video-stage">
                  <video
                    key={`${camera}-${videoRetryKey}`}
                    ref={(element) => { videos.current[index] = element; }}
                    preload="metadata"
                    playsInline
                    aria-label={`${camera} recorded video`}
                    src={`${API}/api/recordings/${camera}`}
                    onLoadedMetadata={(event) => {
                      const loadedDuration = event.currentTarget.duration;
                      setMediaDurations((current) => current.map((value, itemIndex) =>
                        itemIndex === index && Number.isFinite(loadedDuration) ? loadedDuration : value,
                      ));
                      syncVideosAt(playbackTimeRef.current, playing);
                      setCameraErrors((current) => {
                        const next = { ...current };
                        delete next[camera];
                        return next;
                      });
                    }}
                    onError={(event) => {
                      const mediaError = event.currentTarget.error;
                      const reason = mediaError?.message || `media error ${mediaError?.code ?? "unknown"}`;
                      setCameraErrors((current) => ({
                        ...current,
                        [camera]: `Recording unavailable (${reason}).`,
                      }));
                    }}
                  />
                  {data && analysisConfirmed[camera] && currentSamples.map((sample) => {
                    const key = trackKey(camera, sample.local_track_id);
                    const matched = selectedTrack !== null && isSelectedTrack(selectedTrack, links, key);
                    return (
                      <button
                        type="button"
                        key={sample.local_track_id}
                        className={`detection-box${matched ? " detection-box--selected" : ""}`}
                        onClick={() => selectBox(camera, sample)}
                        aria-label={`${matched ? "Selected" : "Select or confirm"} track ${key}`}
                        style={{
                          left: `${sample.bbox[0] / data.width * 100}%`,
                          top: `${sample.bbox[1] / data.height * 100}%`,
                          width: `${(sample.bbox[2] - sample.bbox[0]) / data.width * 100}%`,
                          height: `${(sample.bbox[3] - sample.bbox[1]) / data.height * 100}%`,
                        }}
                      >
                        <span>{matched ? `${selectedRecordId}${likelyLinks[key] ? " · likely" : ""}` : key}</span>
                      </button>
                    );
                  })}
                  {cameraError && <p className="camera-error-overlay" role="status">{cameraError}</p>}
                </div>
              ) : (
                <div className="camera-source-unavailable">
                  {recordingManifestStatus === "loading"
                    ? "Checking local recordings…"
                    : recordingManifestStatus === "error"
                      ? "Could not check recordings. Retry the camera sources."
                      : "No video uploaded for this camera yet."}
                </div>
              )}
              <label className="recording-upload">
                {uploadingCamera === camera ? "Uploading…" : "Add MP4 video"}
                <input
                  type="file"
                  accept="video/mp4,.mp4"
                  disabled={uploadingCamera !== null}
                  onChange={(event) => {
                    const file = event.currentTarget.files?.[0];
                    if (file) void uploadRecording(camera, file);
                    event.currentTarget.value = "";
                  }}
                />
              </label>
              {recordingAvailability[camera] && data && (
                <label className="analysis-match-control">
                  <input
                    type="checkbox"
                    checked={Boolean(analysisConfirmed[camera])}
                    onChange={(event) => {
                      setAnalysisConfirmed((current) => ({ ...current, [camera]: event.currentTarget.checked }));
                      clearMapHistory();
                    }}
                  />
                  I verified this video matches the loaded detections
                </label>
              )}
              {recordingAvailability[camera] && !analysisConfirmed[camera] && (
                <p className="recording-analysis-note">
                  {data
                    ? "Existing detections stay hidden until you verify they match this video."
                    : "Video only — no matching detection analysis is loaded."}
                </p>
              )}
              <label className="recording-offset">
                Recording start offset (seconds)
                <input
                  type="number"
                  min="0"
                  step="0.1"
                  value={offsets[index]}
                  onChange={(event) => updateOffset(index, Math.max(0, Number(event.target.value) || 0))}
                />
              </label>
            </article>
          );
        })}
      </div>

      <div className="shared-playback-controls">
        <div className="playback-buttons">
          <button type="button" onClick={play} disabled={analysisStatus !== "ready"}>Play together</button>
          <button type="button" onClick={pause} disabled={!playing}>Pause all</button>
          <button type="button" onClick={reset}>Reset replay</button>
          <button type="button" onClick={retryCameraSources}>Retry camera sources</button>
        </div>
        <label className="shared-time-control">
          <span>Shared replay time (from earliest recording start)</span>
          <input
            type="range"
            min="0"
            max={duration || 0}
            step="0.1"
            value={Math.min(playbackTime, duration)}
            disabled={duration <= 0}
            onChange={(event) => seek(Number(event.target.value))}
          />
          <output>{formatTime(playbackTime)} / {formatTime(duration)}</output>
        </label>
      </div>
      <p className="replay-status" role="status">{message}</p>
      <p className="replay-status" role="status">{mapStatus}</p>

      <details>
        <summary>Review appearance match candidates ({analysis?.candidates.length || 0})</summary>
        <p>Likely matches are not verified identities. Compare the recordings and confirm only when the same participant is independently established.</p>
        {analysis?.candidates.map((candidate, index) => {
          const source = trackKey(candidate.source_camera_id, candidate.source_local_track_id);
          const target = trackKey(candidate.target_camera_id, candidate.target_local_track_id);
          const linked = selectedTrack !== null &&
            isSelectedTrack(selectedTrack, links, source) &&
            isSelectedTrack(selectedTrack, links, target);
          return (
            <div className="candidate-row" key={`${source}-${target}-${index}`}>
              <span>{source} ↔ {target} · similarity {candidate.similarity.toFixed(3)}</span>
              <button type="button" onClick={() => confirm(candidate)}>
                {linked ? `Linked to ${selectedRecordId} (verify)` : "Confirm same person"}
              </button>
            </div>
          );
        })}
        <p>If a person is visibly the same but no candidate is listed, choose the two track labels and confirm them manually.</p>
        {[manualSource, manualTarget].map((value, index) => (
          <select
            key={index}
            value={value}
            onChange={(event) => (index === 0 ? setManualSource : setManualTarget)(event.target.value)}
          >
            <option value="">Choose track</option>
            {analysis && cameras.flatMap((camera) =>
              [...new Set((analysis.cameras[camera]?.samples || []).map((sample) => trackKey(camera, sample.local_track_id)))]
                .sort()
                .map((key) => <option key={key} value={key}>{key}</option>),
            )}
          </select>
        ))}
        <button type="button" onClick={confirmManual}>Confirm selected tracks are the same person</button>
      </details>
    </section>
  );
}

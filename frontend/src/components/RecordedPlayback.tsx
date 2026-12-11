import { useEffect, useRef, useState } from "react";
import { isSelectedTrack, likelyMatchesForSelected, linkSelectedTracks, shouldApplyPositionResponse, trackRoot } from "../services/playbackSelection";

const API = "http://127.0.0.1:8000";
const cameras = ["CAM_01", "CAM_02", "CAM_03"];
interface Sample { time: number; local_track_id: number; bbox: number[]; confidence: number }
interface Candidate { source_camera_id: string; source_local_track_id: number; target_camera_id: string; target_local_track_id: number; similarity: number; similarity_p90?: number; auto_eligible?: boolean }
interface Analysis { interval: number; cameras: Record<string, { fps: number; width: number; height: number; samples: Sample[] }>; candidates: Candidate[] }
const trackKey = (camera: string, id: number) => `${camera}:${id}`;

export function RecordedPlayback() {
  const videos = useRef<(HTMLVideoElement | null)[]>([]);
  const timers = useRef<number[]>([]);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [offsets, setOffsets] = useState([0, 0, 0]);
  const [links, setLinks] = useState<Record<string, string>>({});
  const [likelyLinks, setLikelyLinks] = useState<Record<string, string>>({});
  const [selectedTrack, setSelectedTrack] = useState<string | null>(null);
  const [samples, setSamples] = useState<Record<string, Sample[]>>({});
  const [message, setMessage] = useState("Play the videos and click the person in Camera 1 to start tracking.");
  const [playing, setPlaying] = useState(false);
  const [mapStatus, setMapStatus] = useState("Select a person in Camera 1.");
  const [manualSource, setManualSource] = useState("");
  const [manualTarget, setManualTarget] = useState("");
  useEffect(() => { fetch(`${API}/api/recordings/analysis`).then((r) => r.ok ? r.json() : Promise.reject()).then(setAnalysis).catch(() => setMessage("Analysis unavailable. Run the three-camera analysis command in the project instructions.")); }, []);
  const getId = (key: string) => {
    const root = trackRoot(links, key);
    const allKeys = analysis ? cameras.flatMap((camera) => [...new Set((analysis.cameras[camera]?.samples || []).map((sample) => trackKey(camera, sample.local_track_id)))]).sort() : [];
    const index = allKeys.indexOf(root);
    return index >= 0 ? `PERSON_${String(index + 1).padStart(4, "0")}` : root;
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
    setLikelyLinks((old) => { const next = { ...old }; delete next[source]; delete next[target]; return next; });
    // Existing paths use the old identities and cannot safely be merged.
    window.dispatchEvent(new CustomEvent("recorded-tracking-reset"));
    setMessage("Tracks linked. Press Play together to rebuild the path with the shared ID.");
  };
  const confirmManual = () => {
    const [sourceCamera, sourceId] = manualSource.split(":");
    const [targetCamera, targetId] = manualTarget.split(":");
    if (!sourceCamera || !targetCamera || sourceCamera === targetCamera || !sourceId || !targetId) {
      setMessage("Choose two tracks from different cameras.");
      return;
    }
    confirm({ source_camera_id: sourceCamera, source_local_track_id: Number(sourceId), target_camera_id: targetCamera, target_local_track_id: Number(targetId), similarity: 0 });
  };
  const pause = () => { timers.current.forEach(clearTimeout); timers.current = []; videos.current.forEach((video) => video?.pause()); setPlaying(false); };
  const play = () => {
    pause();
    const earliest = Math.min(...offsets);
    videos.current.forEach((video, index) => {
      if (!video) return;
      video.currentTime = 0;
      timers.current.push(window.setTimeout(() => { video.play().catch(() => setMessage("Playback was blocked by your browser.")); }, (offsets[index] - earliest) * 1000));
    });
    window.dispatchEvent(new CustomEvent("recorded-tracking-reset"));
    setPlaying(true);
    setMessage(selectedTrack ? "Tracking the selected person. Verify recording offsets using a shared event." : "Click the person in Camera 1 to start tracking.");
  };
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
        current[camera] = data.samples.filter((sample) => Math.abs(sample.time - nearestTime) < tolerance / 3);
        current[camera].forEach((sample) => {
          const key = trackKey(camera, sample.local_track_id);
          if (selectedTrack && isSelectedTrack(selectedTrack, links, key)) {
            observations.push({ camera_id: camera, bbox_xyxy: sample.bbox, global_track_id: getId(selectedTrack) });
          }
        });
      });
      setSamples(current);
      const sequence = ++requestSequence;
      try {
        const response = await fetch(`${API}/api/recordings/positions`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(observations) });
        if (!response.ok) throw new Error("Map request failed");
        const positions = await response.json();
        if (!cancelled && shouldApplyPositionResponse(sequence, lastApplied)) {
          lastApplied = sequence;
          window.dispatchEvent(new CustomEvent("recorded-tracking-positions", { detail: { positions, observedIds: [...new Set(observations.map((observation) => observation.global_track_id))] } }));
          setMapStatus(!selectedTrack ? "Select a person in Camera 1." : positions.length ? `Map: selected person located by ${positions[0].camera_id} (provisional).` : observations.length ? "Selected person detected, but outside the calibrated map area." : "No confirmed view of the selected person at this time. Confirm matches below.");
        }
      } catch { if (!cancelled) { setMessage("Cannot update positions; check the backend connection."); setMapStatus("Map connection unavailable."); } }
    };
    void tick();
    const timer = window.setInterval(() => void tick(), 100);
    return () => { cancelled = true; clearInterval(timer); };
  }, [playing, analysis, links, selectedTrack]);
  const selectBox = (camera: string, sample: Sample) => {
    const key = trackKey(camera, sample.local_track_id);
    if (camera === "CAM_01") {
      setSelectedTrack(key);
      const likely = likelyMatchesForSelected(key, analysis?.candidates || []);
      setLinks(likely);
      setLikelyLinks(likely);
      window.dispatchEvent(new CustomEvent("recorded-tracking-reset"));
      setMessage(`Selected ${key}. ${Object.keys(likely).length} likely appearance match(es) linked automatically; verify them in the videos.`);
    } else if (selectedTrack) {
      const [sourceCamera, sourceId] = selectedTrack.split(":");
      confirm({ source_camera_id: sourceCamera, source_local_track_id: Number(sourceId), target_camera_id: camera, target_local_track_id: sample.local_track_id, similarity: 0 });
    } else {
      setMessage("Select the person in Camera 1 first.");
    }
  };
  return <section className="events-panel"><div className="section-heading"><div><h3>Three-Camera Playback</h3><p>Click a person in Camera 1. Likely matches are linked automatically; verify them in the other camera views.</p></div></div>
    <div className="camera-grid">{cameras.map((camera, index) => {
      const data = analysis?.cameras[camera];
      return <div className="camera-card" key={camera}><strong>{camera}</strong><div style={{ position: "relative" }}><video ref={(element) => { videos.current[index] = element; }} controls preload="metadata" style={{ display: "block", width: "100%" }} src={`${API}/api/recordings/${camera}`} />
        {data && (samples[camera] || []).map((sample) => {
          const key = trackKey(camera, sample.local_track_id);
          const matched = selectedTrack && isSelectedTrack(selectedTrack, links, key);
          return <button type="button" key={sample.local_track_id} onClick={() => selectBox(camera, sample)} aria-label={`${camera === "CAM_01" ? "Select" : "Confirm match for"} ${key}`} style={{ position: "absolute", left: `${sample.bbox[0] / data.width * 100}%`, top: `${sample.bbox[1] / data.height * 100}%`, width: `${(sample.bbox[2] - sample.bbox[0]) / data.width * 100}%`, height: `${(sample.bbox[3] - sample.bbox[1]) / data.height * 100}%`, border: `2px solid ${matched ? "#4ade80" : "#fbbf24"}`, background: "transparent", padding: 0, textAlign: "left", cursor: "pointer" }}><span style={{ background: "#10251c", color: "white", fontSize: 11, position: "absolute", top: 0, left: 0, whiteSpace: "nowrap" }}>{matched ? `${getId(selectedTrack)}${likelyLinks[key] ? " · likely" : ""}` : key}</span></button>;
        })}
      </div><label>Start offset (seconds) <input type="number" step="0.1" value={offsets[index]} onChange={(event) => setOffsets((old) => old.map((value, i) => i === index ? Number(event.target.value) : value))} /></label></div>;
    })}</div>
    <div className="floor-plan-toolbar"><button onClick={play}>Play together</button><button onClick={pause}>Pause all</button></div><p>{message}</p><p role="status">{mapStatus}</p>
    <details open><summary>Review appearance match candidates ({analysis?.candidates.length || 0})</summary><p>Automatic links are likely matches, not verified identities. Compare the videos; click another camera's box or use the controls below to correct a match.</p>{analysis?.candidates.map((candidate, index) => <div key={index}><span>{trackKey(candidate.source_camera_id, candidate.source_local_track_id)} ↔ {trackKey(candidate.target_camera_id, candidate.target_local_track_id)} · similarity {candidate.similarity.toFixed(3)} </span><button onClick={() => confirm(candidate)}>{getId(trackKey(candidate.source_camera_id, candidate.source_local_track_id)) === getId(trackKey(candidate.target_camera_id, candidate.target_local_track_id)) ? "Linked (verify)" : "Confirm same person"}</button></div>)}
      <p>If a person is visibly the same but no candidate is listed, choose the two track labels and confirm them manually.</p>
      {[manualSource, manualTarget].map((value, index) => <select key={index} value={value} onChange={(event) => (index === 0 ? setManualSource : setManualTarget)(event.target.value)}><option value="">Choose track</option>{analysis && cameras.flatMap((camera) => [...new Set((analysis.cameras[camera]?.samples || []).map((sample) => trackKey(camera, sample.local_track_id)))]).sort().map((key) => <option key={key} value={key}>{key} ({getId(key)})</option>)}</select>)} <button onClick={confirmManual}>Confirm selected tracks are the same person</button>
    </details>
  </section>;
}

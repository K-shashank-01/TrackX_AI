import { useEffect, useState } from "react";

const API = "http://127.0.0.1:8000";
type Track = { observation_id: string; local_track_id: number; frame_id: number; source_time_s: number; bbox_xyxy: number[]; reference_available: boolean; reference_reason?:string | null; candidate_score?:number };
type View = { width: number; height: number; image_base64: string; video_time_s: number; tracks: Track[]; ended?: boolean; shadow_match?:{status:string; reason?:string; observations?:number} | null };
type Target = { global_track_id: string | null; identity_status: string; reference_count: number; gallery_ready: boolean; cross_camera_auto_confirmation:boolean; memberships: { camera_id: string; local_track_id: number; association_method?:string }[] };
type Position = {x_m:number; y_m:number; camera_id:string; status:string; break_before:boolean};
type State = { state: string; paused: boolean; error: string | null; time_quality: string; cameras: Record<string, View>; target: Target; position:Position | null; provisional_position?:Position | null; position_reason?:string | null; last_known_position?:Position | null; trajectory:Position[] };
type Floor = {loaded:boolean; floor_vertices?:number[][]; cameras:Record<string,string>; floor_image_available?:boolean};
const cameraId = (number:number) => `CAM_${String(number).padStart(2,"0")}`;

export function RunPlayback() {
  const [files, setFiles] = useState([1,2,3,4].map(i => `camera_${i}.mp4`));
  const [tracker, setTracker] = useState("botsort");
  const [device, setDevice] = useState("cpu");
  const [frameStride, setFrameStride] = useState(1);
  const [startTime, setStartTime] = useState(0);
  const [timing, setTiming] = useState<object | null>(null);
  const [state, setState] = useState<State | null>(null);
  const [floor, setFloor] = useState<Floor | null>(null);
  const [validationCamera, setValidationCamera] = useState("CAM_01");
  const [validationText, setValidationText] = useState("");
  const [validationEvidence, setValidationEvidence] = useState("");
  const [message, setMessage] = useState("Start playback, pause, and select a person.");

  const refresh = async () => {
    const response = await fetch(`${API}/api/playback`);
    if (response.ok) setState(await response.json());
    const calibration = await fetch(`${API}/api/calibration`);
    if (calibration.ok) setFloor(await calibration.json());
  };
  useEffect(() => {
    void refresh().catch(() => {});
    const timer = window.setInterval(() => void refresh().catch(() => {}), 750);
    return () => window.clearInterval(timer);
  }, []);
  const request = async (path: string, body?: object) => {
    const response = await fetch(`${API}${path}`, { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(body || {}) });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Request failed");
    await refresh();
    return data;
  };
  const start = () => request("/api/playback/start", {files, tracker, device, timing, frame_stride:frameStride, start_time_s:startTime})
    .then(() => setMessage("Starting playback. Video-relative times are not synchronized."))
    .catch(error => setMessage(error.message));
  const select = async (track: Track) => {
    if (!track.reference_available) { setMessage(`Cannot select this frame: ${(track.reference_reason || "clear appearance sample unavailable").replace(/_/g," ")}. Try another frame.`); return; }
    try {
      await request("/api/playback/pause", {paused:true});
      const target = await request(state?.target.global_track_id ? "/api/target/confirm-visible-match" : "/api/target/select", {observation_id:track.observation_id,frame_id:track.frame_id,source_time_s:track.source_time_s});
      setMessage(state?.target.global_track_id ? `Operator-confirmed match for ${target.global_track_id}.` : `Selected ${target.global_track_id}. Add verified references and resume playback.`);
    } catch (error) { setMessage(error instanceof Error ? error.message : "Selection failed"); }
  };
  const clearTarget = async () => {
    const response=await fetch(`${API}/api/target`,{method:"DELETE"});
    if (response.ok) { await refresh(); setMessage("Target and reference gallery cleared."); }
    else setMessage("Could not clear the selected target.");
  };
  const addReference = async (track: Track) => {
    try {
      const result = await request("/api/target/verified-references", {observation_id:track.observation_id});
      setMessage(`Added verified reference ${result.reference_count}/10.`);
    } catch (error) { setMessage(error instanceof Error ? error.message : "Could not add reference"); }
  };
  const importFloor = async (file: File) => {
    try {
      await request("/api/calibration/import", JSON.parse(await file.text()));
      setMessage("Floor export imported. Cameras remain unavailable for mapping until independently validated.");
    } catch (error) { setMessage(error instanceof Error ? error.message : "Invalid calibration file"); }
  };
  const validateFloor = async () => {
    try {
      const rows=validationText.trim().split("\n").map(line => line.split(",").map(v => Number(v.trim())));
      if (rows.length<2 || rows.some(row => row.length!==4 || row.some(v => !Number.isFinite(v)))) throw new Error("Enter at least two lines of image_x,image_y,ground_x_m,ground_y_m.");
      const points=rows.map(([x,y,gx,gy]) => ({image:[x,y],ground_m:[gx,gy]}));
      const result=await request("/api/calibration/validate",{camera_id:validationCamera,points,evidence:validationEvidence});
      setMessage(`${validationCamera} validation p95: ${result.p95.toFixed(3)} m. Verify measurements before relying on the map.`);
    } catch (error) { setMessage(error instanceof Error ? error.message : "Validation failed"); }
  };
  const vertices = floor?.floor_vertices || [];
  const xs = vertices.map(p => p[0]), ys = vertices.map(p => p[1]);
  const minX=Math.min(...xs), minY=Math.min(...ys), spanX=Math.max(...xs)-minX, spanY=Math.max(...ys)-minY;
  const scale = Math.min(380/spanX,240/spanY);
  const mapPoint = (x:number,y:number) => `${(400-spanX*scale)/2+(x-minX)*scale},${(260-spanY*scale)/2+(y-minY)*scale}`;
  const segments: Position[][]=[];
  for (const p of state?.trajectory || []) {
    if (!segments.length || p.break_before) segments.push([]);
    segments[segments.length-1].push(p);
  }
  const selectedId = state?.target.global_track_id;
  const verified = files.filter((_,i) => floor?.cameras[cameraId(i+1)]?.startsWith("validated")).length;
  const running = state?.state === "running" && !state.paused;
  const matchingReady = Boolean(state?.target.cross_camera_auto_confirmation && state?.target.gallery_ready);
  return <section className="workspace" aria-label="Recorded camera workspace">
    <div className="workspace-heading">
      <div><div className="section-kicker"><span className="kicker-line" /> TRACKING WORKSPACE</div><h2>Camera overview</h2><p>Select a person in any camera to begin tracking.</p></div>
      <div className="playback-controls">
        <button className="button button-primary" onClick={start}><span aria-hidden="true">&#9654;</span> Start playback</button>
        <button className="button button-secondary" onClick={() => request("/api/playback/pause",{paused:!state?.paused}).catch(error => setMessage(error.message))}>{state?.paused ? "Resume" : "Pause"}</button>
        <button className="button button-quiet" onClick={() => request("/api/playback/stop").catch(error => setMessage(error.message))}>Stop</button>
      </div>
    </div>

    <div className="workspace-status">
      <div className="status-item"><span className={`status-indicator ${running ? "is-active" : ""}`} /><span>{state?.paused ? "Paused" : state?.state || "Offline"}</span></div>
      <div className="status-divider" /><div className="status-item"><span className="status-caption">TARGET</span><strong>{selectedId || "Not selected"}</strong></div>
      <div className="status-divider" /><div className="status-item"><span className="status-caption">REFERENCES</span><strong>{state?.target.reference_count || 0}<span className="status-muted"> / 10</span></strong></div>
      <div className="status-divider" /><div className="status-item"><span className={`status-indicator ${matchingReady ? "is-active" : "is-warning"}`} /><span>{matchingReady ? "Matching ready" : state?.target.cross_camera_auto_confirmation ? "More references needed" : "Matching not verified"}</span></div>
      {selectedId && <button className="text-button clear-target" onClick={() => void clearTarget()}>Clear target</button>}
    </div>

    <div className="workspace-layout">
      <div className="feed-area">
        <div className="panel-title"><div><h3>Camera feeds</h3><p>Click a person to select; after selection, click the same person in another view to confirm a match.</p></div><span className="count-badge">{String(files.length).padStart(2,'0')} CAMERAS</span></div>
        <div className="feed-grid">{files.map((_,index) => { const i=index+1;
          const camera=cameraId(i), view=state?.cameras[camera];
          return <article className="feed-card" key={camera}>
            <div className="feed-heading"><div className="feed-name"><span className="feed-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none"><rect x="3" y="6" width="12" height="12" rx="2"/><path d="m15 10 5-3v10l-5-3"/></svg></span><div><strong>Camera {String(i).padStart(2,"0")}</strong><small>{camera}</small></div></div><span className={`feed-status ${view && !view.ended ? "has-feed" : ""}`}><span />{view?.ended ? "Ended" : view ? `${view.video_time_s.toFixed(1)}s` : "Waiting"}</span></div>
            {view ? <div className="feed-image" style={{display:"flex",justifyContent:"center"}}><div style={{position:"relative",height:"100%",aspectRatio:`${view.width}/${view.height}`,maxWidth:"100%"}}><img alt={`${camera} recording`} src={`data:image/jpeg;base64,${view.image_base64}`} />
              {view.tracks.map(track => {
                const membership=state?.target.memberships.find(m => m.camera_id===camera && m.local_track_id===track.local_track_id);
                const selected=Boolean(membership);
                const [x1,y1,x2,y2]=track.bbox_xyxy;
                return <button key={track.observation_id} className={`detection-box ${selected ? "is-selected" : ""}`} title={selectedId ? "Confirm this is the selected person" : "Select this person"} aria-label={`${selectedId ? 'Confirm match for' : 'Select'} person ${track.local_track_id} in ${camera}`} onClick={() => !selected && void select(track)} style={{left:`${x1/view.width*100}%`,top:`${y1/view.height*100}%`,width:`${(x2-x1)/view.width*100}%`,height:`${(y2-y1)/view.height*100}%`}}><span>{selected ? `${selectedId}${membership?.association_method==='operator-confirmed' ? ' · manual' : ''}` : track.candidate_score !== undefined ? `Possible ${track.candidate_score.toFixed(2)}` : `Local ${track.local_track_id}`}</span></button>;
              })}
            </div></div> : <div className="feed-empty"><span className="feed-empty-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none"><rect x="3" y="6" width="12" height="12" rx="2"/><path d="m15 10 5-3v10l-5-3"/></svg></span><strong>No video yet</strong><span>Start playback to view this camera</span></div>}
            {selectedId && view?.shadow_match?.reason && <small className="reference-action">Matching: {view.shadow_match.reason}</small>}
            {view?.tracks.filter(t => t.reference_available && state?.target.memberships.some(m => m.camera_id===camera && m.local_track_id===t.local_track_id)).map(t => <button className="text-button reference-action" key={`ref-${t.observation_id}`} onClick={() => void addReference(t)}>+ Add verified reference</button>)}
          </article>;
        })}</div>
      </div>

      <aside className="map-card">
        <div className="panel-title map-title"><div><h3>Floor map</h3><p>Selected person location</p></div><label className="map-import">Import map<input type="file" accept=".json,application/json" onChange={e => e.target.files?.[0] && void importFloor(e.target.files[0])} /></label></div>
        <div className="map-stage">
          {floor?.loaded && vertices.length >= 3 && spanX>0 && spanY>0 ? <svg viewBox="0 0 400 260" aria-label="Floor plan with selected target">
            {floor.floor_image_available ? <image href={`${API}/api/calibration/floor-image`} x={(400-spanX*scale)/2} y={(260-spanY*scale)/2} width={spanX*scale} height={spanY*scale} preserveAspectRatio="none" /> : <polygon points={vertices.map(p => mapPoint(p[0],p[1])).join(" ")} fill="#253c4a" stroke="#6c929e" strokeWidth="2" />}
            {segments.map((segment,index) => <polyline key={index} points={segment.map(p => mapPoint(p.x_m,p.y_m)).join(" ")} fill="none" stroke="#36d6b0" strokeWidth="3" />)}
            {state?.position && <circle cx={mapPoint(state.position.x_m,state.position.y_m).split(",")[0]} cy={mapPoint(state.position.x_m,state.position.y_m).split(",")[1]} r="6" fill="#36d6b0" />}
            {!state?.position && state?.provisional_position && <circle cx={mapPoint(state.provisional_position.x_m,state.provisional_position.y_m).split(",")[0]} cy={mapPoint(state.provisional_position.x_m,state.provisional_position.y_m).split(",")[1]} r="6" fill="none" stroke="#e1b25f" strokeWidth="2" />}
            {!state?.position && state?.last_known_position && <circle cx={mapPoint(state.last_known_position.x_m,state.last_known_position.y_m).split(",")[0]} cy={mapPoint(state.last_known_position.x_m,state.last_known_position.y_m).split(",")[1]} r="6" fill="none" stroke="#e1b25f" strokeWidth="2" strokeDasharray="3 2" />}
          </svg> : <div className="map-empty">Import a floor map to get started</div>}
        </div>
        <div className="map-meta"><span className={`map-dot ${state?.position ? "is-active" : "is-warning"}`} /><span>{state?.position ? `Observed in ${state.position.camera_id}` : state?.provisional_position ? `${state.provisional_position.status === "possible identity match" ? "Possible match" : "Estimated"} in ${state.provisional_position.camera_id}` : state?.last_known_position ? `Last seen in ${state.last_known_position.camera_id}` : "Position unavailable"}</span></div>
        <div className="map-calibration"><div><span>Camera calibration</span><strong>{verified} / {files.length} checked</strong></div><div className="calibration-chips">{files.map((_,index) => { const i=index+1; const value=floor?.cameras[cameraId(i)]; const ok=value?.startsWith("validated"); return <span className={ok ? "cal-chip is-verified" : "cal-chip"} key={i} title={value || "No calibration loaded"}>C{i}</span>; })}</div></div>
        <div className="map-hint"><span aria-hidden="true">i</span><p>{state?.position ? "Showing the observed position." : state?.position_reason || "Select a person to show their position."}</p></div>
      </aside>
    </div>
    <div className="workspace-footer"><span className={`footer-dot ${state?.error ? "is-error" : ""}`} /><span role="status">{state?.error ? `Error: ${state.error}` : message}</span><span className="footer-time" title={state?.time_quality || "Timing unknown"}>{!state?.time_quality ? "Timing unknown" : state.time_quality.includes("unverified") || state.time_quality.includes("not independently verified") ? "Timing unverified" : "Timing supplied"}</span></div>

    <details className="settings-panel"><summary><span>Playback &amp; calibration settings</span><span className="settings-chevron" aria-hidden="true">&#8964;</span></summary>
      <div className="settings-content"><div className="settings-section"><div><h4>Recording sources</h4><p>MP4 filenames in the sample-videos folder.</p></div><div className="source-grid">{files.map((file,index) => <label key={index}>Camera {index+1}<input value={file} onChange={event => setFiles(old => old.map((v,i) => i===index ? event.target.value : v))} /></label>)}</div><div className="playback-controls"><button className="button button-quiet" onClick={() => setFiles(old => [...old,`camera_${old.length+1}.mp4`])}>Add camera</button>{files.length>1 && <button className="button button-quiet" onClick={() => setFiles(old => old.slice(0,-1))}>Remove last camera</button>}</div></div>
        <div className="settings-section settings-inline"><label>Tracker<select value={tracker} onChange={e => setTracker(e.target.value)}><option value="botsort">BoxMOT BoT-SORT</option><option value="deepocsort">BoxMOT Deep OC-SORT</option><option value="bytetrack">ByteTrack baseline</option></select></label><label>Device<select value={device} onChange={e => setDevice(e.target.value)}><option value="cpu">CPU</option><option value="cuda:0">NVIDIA GPU</option></select></label><label>Frame sampling (whole video)<select value={frameStride} onChange={e => setFrameStride(Number(e.target.value))}><option value={1}>Every frame</option><option value={5}>Preview: 1 in 5 frames</option><option value={10}>Faster: 1 in 10 frames</option></select></label><label>Start at (seconds)<input type="number" min="0" step="0.5" value={startTime} onChange={e => setStartTime(Number(e.target.value))} /></label><label className="file-control">Measured timing JSON<input type="file" accept=".json,application/json" onChange={e => { const file=e.target.files?.[0]; if (file) void file.text().then(text => { setTiming(JSON.parse(text)); setMessage("Timing loaded; alignment is still subject to verification."); }).catch(() => setMessage("Could not read timing JSON.")); }} /></label></div>
        <details className="validation-details"><summary>Validate camera calibration</summary><p>Enter at least two independently measured points: image x, image y, ground x (m), ground y (m).</p><div className="validation-grid"><label>Camera<select value={validationCamera} onChange={e => setValidationCamera(e.target.value)}>{files.map((_,index) => <option key={index} value={cameraId(index+1)}>{cameraId(index+1)}</option>)}</select></label><label>Measurement evidence<input value={validationEvidence} onChange={e => setValidationEvidence(e.target.value)} placeholder="How points were measured" /></label><label className="validation-points">Measured points<textarea value={validationText} onChange={e => setValidationText(e.target.value)} rows={3} placeholder="image x, image y, ground x, ground y" /></label></div><button className="button button-secondary" onClick={() => void validateFloor()}>Validate points</button></details>
      </div>
    </details>
  </section>;
}

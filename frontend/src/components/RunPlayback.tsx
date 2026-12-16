import { useEffect, useState } from "react";

const API = "http://127.0.0.1:8000";
type Track = { observation_id: string; local_track_id: number; frame_id: number; source_time_s: number; bbox_xyxy: number[]; reference_available: boolean; candidate_score?:number };
type View = { width: number; height: number; image_base64: string; video_time_s: number; tracks: Track[] };
type Target = { global_track_id: string | null; identity_status: string; reference_count: number; gallery_ready: boolean; cross_camera_auto_confirmation:boolean; memberships: { camera_id: string; local_track_id: number }[] };
type Position = {x_m:number; y_m:number; camera_id:string; status:string; break_before:boolean};
type State = { state: string; paused: boolean; error: string | null; time_quality: string; cameras: Record<string, View>; target: Target; position:Position | null; trajectory:Position[] };
type Floor = {loaded:boolean; floor_vertices?:number[][]; cameras:Record<string,string>};

export function RunPlayback() {
  const [files, setFiles] = useState([1,2,3,4,5].map(i => `cam_${i}f.mp4`));
  const [tracker, setTracker] = useState("botsort");
  const [device, setDevice] = useState("cpu");
  const [timing, setTiming] = useState<object | null>(null);
  const [state, setState] = useState<State | null>(null);
  const [floor, setFloor] = useState<Floor | null>(null);
  const [validationCamera, setValidationCamera] = useState("CAM_01");
  const [validationText, setValidationText] = useState("");
  const [validationEvidence, setValidationEvidence] = useState("");
  const [message, setMessage] = useState("Put five recordings in sample-videos, then start playback.");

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
  const start = () => request("/api/playback/start", {files, tracker, device, timing})
    .then(() => setMessage("Starting playback. Video-relative times are not synchronized."))
    .catch(error => setMessage(error.message));
  const select = async (track: Track) => {
    if (!track.reference_available) { setMessage("Wait for a clear, sampled person box before selecting."); return; }
    try {
      await request("/api/playback/pause", {paused:true});
      const target = await request("/api/target/select", {observation_id:track.observation_id,frame_id:track.frame_id,source_time_s:track.source_time_s});
      setMessage(`Selected ${target.global_track_id}. Cross-camera matches remain unconfirmed until timing and calibration are validated.`);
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
  return <section className="events-panel">
    <div className="section-heading"><div><h3>Five-Camera Playback</h3><p>Click a clear person box to select. Camera times are provisional until verified.</p></div></div>
    <div className="floor-plan-toolbar">{files.map((file,index) => <label key={index}>C{index+1} <input value={file} onChange={event => setFiles(old => old.map((v,i) => i===index ? event.target.value : v))} /></label>)}</div>
    <label>Optional measured timing JSON <input type="file" accept=".json,application/json" onChange={e => { const file=e.target.files?.[0]; if (file) void file.text().then(text => { setTiming(JSON.parse(text)); setMessage("Timing loaded; alignment is still subject to verification."); }).catch(() => setMessage("Could not read timing JSON.")); }} /></label>
    <div className="floor-plan-toolbar"><label>Tracker <select value={tracker} onChange={e => setTracker(e.target.value)}><option value="botsort">BoxMOT BoT-SORT</option><option value="deepocsort">BoxMOT Deep OC-SORT</option><option value="bytetrack">ByteTrack baseline</option></select></label><label>Device <select value={device} onChange={e => setDevice(e.target.value)}><option value="cpu">CPU</option><option value="cuda:0">NVIDIA GPU</option></select></label>
      <button onClick={start}>Start</button><button onClick={() => request("/api/playback/pause",{paused:!state?.paused}).catch(error => setMessage(error.message))}>{state?.paused ? "Resume" : "Pause"}</button><button onClick={() => request("/api/playback/stop").catch(error => setMessage(error.message))}>Stop</button><button onClick={() => void clearTarget()}>Clear target</button></div>
    <p role="status">{message} {state?.error && `Error: ${state.error}`}</p>
    <p>Status: {state?.state || "offline"} · {state?.time_quality || "timing unknown"} · Target: {state?.target.global_track_id || "none"} ({state?.target.identity_status || "LOST"}) · References: {state?.target.reference_count || 0}/10</p>
    <p>Automatic cross-camera matching: {state?.target.cross_camera_auto_confirmation ? "gated by repeated appearance and position evidence" : "disabled until all timing and calibration checks pass"}.</p>
    <label>Import calibration website JSON <input type="file" accept=".json,application/json" onChange={e => e.target.files?.[0] && void importFloor(e.target.files[0])} /></label>
    {floor?.loaded && <div><p>Camera calibration: {Object.entries(floor.cameras).map(([camera,status]) => `${camera}: ${status}`).join(" · ")}</p>
      {vertices.length >= 3 && spanX>0 && spanY>0 && <svg viewBox="0 0 400 260" style={{width:"min(100%, 600px)",background:"#101827"}} aria-label="Floor plan with selected target">
        <polygon points={vertices.map(p => mapPoint(p[0],p[1])).join(" ")} fill="#263953" stroke="#9aaac0" />
        {segments.map((segment,index) => <polyline key={index} points={segment.map(p => mapPoint(p.x_m,p.y_m)).join(" ")} fill="none" stroke="#4ade80" strokeWidth="2" />)}
        {state?.position && <circle cx={mapPoint(state.position.x_m,state.position.y_m).split(",")[0]} cy={mapPoint(state.position.x_m,state.position.y_m).split(",")[1]} r="5" fill="#4ade80" />}
      </svg>}
      <p>{state?.position ? `Selected target: ${state.position.status}, ${state.position.camera_id}` : "No validated observed position available."}</p>
      <details><summary>Validate a camera with independently measured points</summary><p>Enter one point per line as image_x,image_y,ground_x_m,ground_y_m. Use at least two points different from the calibration points.</p>
        <select value={validationCamera} onChange={e => setValidationCamera(e.target.value)}>{[1,2,3,4,5].map(i => <option key={i} value={`CAM_0${i}`}>CAM_0{i}</option>)}</select>
        <textarea value={validationText} onChange={e => setValidationText(e.target.value)} rows={3} placeholder="image x, image y, ground x metres, ground y metres" />
        <input value={validationEvidence} onChange={e => setValidationEvidence(e.target.value)} placeholder="How points were measured" />
        <button onClick={() => void validateFloor()}>Validate measured points</button>
      </details>
    </div>}
    <div className="camera-grid">{[1,2,3,4,5].map(i => {
      const camera=`CAM_0${i}`, view=state?.cameras[camera];
      return <div className="camera-card" key={camera}><strong>{camera}{view ? ` · ${view.video_time_s.toFixed(2)}s` : " · waiting"}</strong>
        {view && <div style={{position:"relative"}}><img alt={`${camera} recording`} src={`data:image/jpeg;base64,${view.image_base64}`} style={{display:"block",width:"100%"}} />
          {view.tracks.map(track => {
            const selected=state?.target.memberships.some(m => m.camera_id===camera && m.local_track_id===track.local_track_id);
            const [x1,y1,x2,y2]=track.bbox_xyxy;
            return <button key={track.observation_id} title="Click to select this person" onClick={() => void select(track)} style={{position:"absolute",left:`${x1/view.width*100}%`,top:`${y1/view.height*100}%`,width:`${(x2-x1)/view.width*100}%`,height:`${(y2-y1)/view.height*100}%`,border:`2px solid ${selected ? "#4ade80":"#fbbf24"}`,background:"transparent",padding:0,textAlign:"left"}}><span style={{background:"#10251c",color:"white",fontSize:11}}>{selected ? state?.target.global_track_id : track.candidate_score !== undefined ? `POSSIBLE ${track.candidate_score.toFixed(2)}` : `local ${track.local_track_id}`}</span></button>;
          })}
        </div>}
        {view?.tracks.filter(t => t.reference_available && state?.target.memberships.some(m => m.camera_id===camera && m.local_track_id===t.local_track_id)).map(t => <button key={`ref-${t.observation_id}`} onClick={() => void addReference(t)}>Add this verified reference</button>)}
      </div>;
    })}</div>
  </section>;
}

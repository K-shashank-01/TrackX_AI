import { useEffect, useRef, useState } from "react";

import { LiveControls, useLiveHealth } from "./LiveControls";
import { Diagnostics } from "./Diagnostics";

const API = "http://127.0.0.1:8000";
type Track = { observation_id: string; local_track_id: number; frame_id: number; source_time_s: number; bbox_xyxy: number[]; reference_available: boolean; reference_reason?:string | null; candidate_score?:number };
type View = { source_time_s:number; width: number; height: number; image_base64: string; video_time_s: number; tracks: Track[]; ended?: boolean; shadow_match?:{status:string; reason?:string; observations?:number} | null };
type Target = { selected_camera?:string; global_track_id: string | null; identity_status: string; reference_count: number; gallery_ready: boolean; cross_camera_auto_confirmation:boolean; memberships: { camera_id: string; local_track_id: number; association_method?:string }[] };
type Position = {age_s?:number;source_time_s:number;x_m:number; y_m:number; camera_id:string; status:string; break_before:boolean};
type State = { camera_count?:number; mode?:"live"|"recorded"; tracker?:string; device?:string; state: string; paused: boolean; error: string | null; time_quality: string; cameras: Record<string, View>; target: Target; position:Position | null; held_estimate?:Position | null; provisional_position?:Position | null; position_reason?:string | null; last_known_position?:Position | null; trajectory:Position[] };
type Floor = {loaded:boolean; floor_vertices?:number[][]; cameras:Record<string,string>; floor_image_available?:boolean; validation_warnings?:Record<string,string>};
const cameraId = (number:number) => `CAM_${String(number).padStart(2,"0")}`;

export function RunPlayback() {
  const [recordings, setFiles] = useState([1,2,3,4].map(i => `camera_${i}.mp4`));
  const [recordingError, setRecordingError] = useState("");
  const [tracker, setTracker] = useState("botsort");
  const [device, setDevice] = useState("cuda:0");
  const [frameStride, setFrameStride] = useState(1);
  const [startTime, setStartTime] = useState(0);
  const [timing, setTiming] = useState<object | null>(null);
  const [snapshot, setState] = useState<State | null>(null);

  const [showLive,setShowLive] = useState(false);
  const active = snapshot?.state === "running" || snapshot?.state === "starting" || snapshot?.state === "stopping";
  const live = active ? snapshot?.mode === "live" : showLive;
  const state = (snapshot?.mode === "live") === live ? snapshot : null;
  const [preferredCount,setPreferredCount] = useState(() => {
    try {
      const saved = Number(localStorage.getItem("trackx.liveCameraCount"));
      if ([1,2,3].includes(saved)) return saved;
    } catch { /* Browser storage is optional. */ }
    return 2;
  });
  const liveCount = live && active ? state?.camera_count ?? preferredCount : preferredCount;
  const files = live ? Array<string>(liveCount).fill("") : recordings;
  useEffect(() => {
    if (active && live) setShowLive(true);
  }, [active,live]);
  const health = useLiveHealth(live);
  const calibrationPath = live ? "/api/live/calibration" : "/api/calibration";
  const [loadedFloor,setFloor] = useState<{path:string;data:Floor}>();
  const floor = loadedFloor?.path===calibrationPath ? loadedFloor.data : null;
  const [calibration, setCalibration] = useState(false);
  const [visited, setVisited] = useState(false);
  const [importing, setImporting] = useState(false);
  const [mapNotice, setMapNotice] = useState("");
  const [revision, setRevision] = useState(0);
  const [message, setMessage] = useState("Start playback and click a person while the video runs.");

  const selecting = useRef(false);
  const refreshId = useRef(0);
  const refresh = async (includeFloor = true) => {
    const id = ++refreshId.current;
    const response = await fetch(`${API}/api/playback`);
    if (response.ok) {
      const snapshot = await response.json();
      if (id === refreshId.current) setState(snapshot);
    }
    if (!includeFloor) return;
    const calibration = await fetch(API+calibrationPath);
    if (calibration.ok) setFloor({path:calibrationPath,data:await calibration.json()});
  };
  useEffect(() => {
    let stopped = false;
    let timer: number;
    let polls = 0;
    const poll = async () => {
      await refresh(polls++ % 20 === 0).catch(() => {});
      if (!stopped) timer = window.setTimeout(poll, document.hidden || calibration ? 1000 : 100);
    };
    void poll();
    return () => { stopped = true; window.clearTimeout(timer); };
  }, [live, calibration]);
  const request = async (path: string, body?: object) => {
    const response = await fetch(`${API}${path}`, { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(body || {}) });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Request failed");
    await refresh();
    return data;
  };
  const start = async () => {
    setRecordingError("");
    try {
      await request("/api/playback/start", {files, tracker, device, timing, frame_stride:frameStride, start_time_s:startTime});
      setMessage("Click the person you want to follow.");
    } catch (error) {
      setRecordingError(error instanceof Error ? error.message : "Could not start playback.");
    }
  };
  const select = async (track: Track) => {
    if (selecting.current) return;
    if (!track.reference_available) {
      const reason = track.reference_reason || "";
      setMessage(reason.includes("overlap") ? "Two people overlap. Click again when they move apart." :
        reason.includes("boundary") ? "Wait until the person is fully in view, then click again." :
        "Choose a clearer view of this person, or try another camera.");
      return;
    }
    try {
      selecting.current = true;
      setMessage("Finding the person you picked...");
      await request(state?.target.global_track_id ? "/api/target/confirm-visible-match" : "/api/target/select", {observation_id:track.observation_id,frame_id:track.frame_id,source_time_s:track.source_time_s});
      setMessage(state?.target.global_track_id ? "Match confirmed." : "Person selected.");
    } catch (error) { setMessage(error instanceof Error ? error.message : "Selection failed"); }
    finally { selecting.current = false; }
  };
  const clearTarget = async () => {
    const response=await fetch(`${API}/api/target`,{method:"DELETE"});
    if (response.ok) { await refresh(); setMessage("Choose another person to follow."); }
    else setMessage("Could not clear the selected target.");
  };
  const addReference = async (track: Track) => {
    try {
      const result = await request("/api/target/verified-references", {observation_id:track.observation_id});
      setMessage(`Added verified reference ${result.reference_count}/10.`);
    } catch (error) { setMessage(error instanceof Error ? error.message : "Could not add reference"); }
  };
  const importFloor = async (files: File[]) => {
    setImporting(true);
    setMapNotice("");
    try {
      const json = files.filter(file => /[.]json$/i.test(file.name));
      const svg = files.filter(file => /[.]svg$/i.test(file.name));
      if (json.length !== 1 || svg.length > 1 || files.length !== json.length + svg.length)
        throw new Error("Select one calibration JSON and optionally its matching SVG together.");
      const data = JSON.parse(await json[0].text());
      if (!Array.isArray(data?.cameras)) throw new Error("Choose a camera calibration export.");
      if (svg.length) data.floor_svg = await svg[0].text();
      await request(calibrationPath+"/import", data);
      setRevision(Date.now());
      setMapNotice("Imported " + files.map(file => file.name).join(" + "));
    } catch (error) {
      setMapNotice(error instanceof Error ? error.message : "Invalid calibration file");
    } finally { setImporting(false); }
  };
  const vertices = floor?.floor_vertices || [];
  const xs = vertices.map(p => p[0]), ys = vertices.map(p => p[1]);
  const minX=Math.min(...xs), minY=Math.min(...ys), spanX=Math.max(...xs)-minX, spanY=Math.max(...ys)-minY;
  const scale = Math.min(380/spanX,240/spanY);
  const mapPoint = (x:number,y:number) => `${(400-spanX*scale)/2+(x-minX)*scale},${(260-spanY*scale)/2+(y-minY)*scale}`;
  const selectedId = state?.target.global_track_id;
  const verified = files.filter((_,i) => floor?.cameras[cameraId(i+1)]?.startsWith("validated")).length;

  const running = state?.state === "running" && !state.paused;
  const cameraName = (id:string) => "Camera " + Number(id.split("_")[1]);
  const location = state?.position;
  const last = state?.last_known_position;
  const held = state?.held_estimate;
  const estimate = state?.provisional_position || held;
  const possible = Object.entries(state?.cameras || {}).filter(([,v]) => !v.ended && v.tracks.some(t => t.candidate_score !== undefined));
  const marker = location || estimate || last;
  const trackerName = (name?:string) => name === "deepocsort" ? "Deep OC-SORT" : name === "bytetrack" ? "ByteTrack" : "BoT-SORT";
  const activeTracker = active && state?.tracker ? state.tracker : tracker;
  const seenAt = last && state?.cameras[last.camera_id]?.source_time_s;
  const elapsed = last && seenAt != null ? Math.max(0, Math.floor(seenAt - last.source_time_s)) : 0;
  const mapStatus = !selectedId ? "No one selected" :
    location ? "Tracking in " + cameraName(location.camera_id) :
    held ? "Last possible sighting in " + cameraName(held.camera_id) + " (" + (held.age_s ?? 0).toFixed(1) + "s ago)" :
    estimate ? (estimate.status === "possible identity match" ? "Possible match in " : "Estimated location in ") + cameraName(estimate.camera_id) :
    last ? "Last seen in " + cameraName(last.camera_id) + (elapsed ? " (" + elapsed + "s ago)" : "") :
    "Searching all cameras";
  const origin = state?.target.selected_camera;
  const searching = origin ? "Looking for them again in " + cameraName(origin) + " and checking the other cameras." : "Searching all cameras.";
  const hint = !selectedId ? "Click a person in any camera to see their location." :
    held ? "Searching again. The faded dot is unconfirmed." + (last ? " Last confirmed in " + cameraName(last.camera_id) + "." : "") :
    estimate?.status === "possible identity match" && estimate.camera_id === origin ? "They may be back in " + cameraName(origin) + ". The dot follows the green box. Click it to confirm." :
    estimate?.status === "possible identity match" ? "The dot follows an unconfirmed match. Click the green box only if you recognize them." :
    possible.length ? "Possible match in " + possible.map(([id])=>cameraName(id)).join(", ") + ". Click the green box only if you recognize them." :
    location ? "The blue dot follows the person you picked." :
    state?.position_reason?.includes("coverage") ? "They are visible outside the mapped area. Tracking continues." :
    state?.position_reason?.includes("Checking") ? "Checking the new location before moving the dot." :
    last ? "Searching all cameras. The faded dot shows the last reliable location." :
    estimate ? "Their feet are hard to see, so this location is approximate." : searching;
  return <>
    <nav className="mode-nav" aria-label="Workspace">
      {["Recorded","Live"].map((label,index) => <button key={label}
        aria-pressed={!calibration && live===Boolean(index)}
        disabled={importing || (active && live!==Boolean(index))}
        onClick={() => {
          setCalibration(false);
          if (live !== Boolean(index)) {
            setMapNotice("");
            setMessage(index ? "Pair a phone and start live tracking." : "Start playback and select a person.");
          }
          setShowLive(Boolean(index));
        }}>{label}</button>)}
      <button aria-pressed={calibration} onClick={() => {setVisited(true); setCalibration(true);}}>Calibration</button>
      {active && <span>{live ? "Live" : "Recorded"} session. Stop to switch sources</span>}
    </nav>
    {visited && <iframe className="calibration-frame" title="Camera calibration and floor plan" src="/calibration.html"
      aria-hidden={!calibration} onLoad={e=>e.currentTarget.contentWindow?.dispatchEvent(new Event("resize"))}/>}
    <section hidden={calibration} className="workspace" aria-label={live ? "Live camera workspace" : "Recorded camera workspace"}>
    {live && <LiveControls active={active} count={liveCount} onCountChange={n=>{
      setPreferredCount(n);
      try { localStorage.setItem("trackx.liveCameraCount",String(n)); } catch { /* Session only. */ }
    }} start={async()=>{
      try { await request("/api/live/start",{camera_count:liveCount}); setMessage("Keep the phone page open. Stop streaming on the phone when finished."); }
      catch(e) { setMessage(e instanceof Error ? e.message : "Unable to start live tracking."); }
    }}/>}
    <div className="workspace-heading">
      <div><h2>{live ? "Live cameras" : "Recorded playback"}</h2><p>{live ? "Select a person in a live feed. Use a fresh calibration for mounted phones." : "Click anyone in a recording to follow them across cameras."}</p></div>
      <div className="playback-controls">
        {!live && !active && <button className="button button-primary" onClick={start}><span aria-hidden="true">&#9654;</span> Start playback</button>}
        {!live && active && <button className="button button-primary" disabled={state?.state!=="running"} onClick={() => request("/api/playback/pause",{paused:!state?.paused}).catch(error => setMessage(error.message))}>{state?.paused ? "Resume" : "Pause"}</button>}
        {active && <button className="button button-quiet" onClick={() => request("/api/playback/stop").catch(error => setMessage(error.message))}>Stop</button>}
      </div>
    </div>

    {!live && !active && <details className="settings-panel" open>
      <summary><span>Recording sources · DAV / MP4</span><span className="settings-chevron" aria-hidden="true">&#8964;</span></summary>
      <div className="settings-content">
        <div className="settings-section">
          <p id="recording-help">Enter one filename per camera, including the extension, in calibration order. TrackX reads files locally from the configured recordings folder (default <code>sample-videos</code>).</p>
          <p>For sensitive footage, set <code>TRACKX_RECORDINGS_DIR</code> to a folder outside OneDrive and other synced locations before launching TrackX.</p>
          <div className="source-grid" style={{gridTemplateColumns:"repeat(auto-fit,minmax(min(100%,220px),1fr))"}}>
            {recordings.map((file,index) => <label key={index}>Camera {index+1}
              <input value={file} aria-describedby="recording-help" autoComplete="off" autoCapitalize="none" spellCheck={false}
                placeholder={`camera_${index+1}.dav`} onChange={event => {
                  const name = event.currentTarget.value;
                  setRecordingError("");
                  setFiles(old => old.map((v,i) => i===index ? name : v));
                }} />
            </label>)}
          </div>
        </div>
        <div className="playback-controls">
          <button className="button button-quiet" onClick={() => {setRecordingError(""); setFiles(old => [...old,`camera_${old.length+1}.mp4`]);}}>Add camera</button>
          {recordings.length>1 && <button className="button button-quiet" onClick={() => {setRecordingError(""); setFiles(old => old.slice(0,-1));}}>Remove last camera</button>}
        </div>
      </div>
    </details>}
    {!live && !active && (recordingError || state?.error) &&
      <div className="workspace-status" role="alert">{recordingError || state?.error}</div>}
    <div className="workspace-status">
      <div className="status-item"><span className={`status-indicator ${running ? "is-active" : ""}`} /><span>{state?.paused ? "Paused" : state?.state || "Waiting"}</span></div>
      {active && <span className="status-item">{trackerName(activeTracker)}</span>}
      <div className="status-divider" /><strong>{!selectedId ? (active ? "Choose a person" : "Ready for tracking") : location ? mapStatus : possible.length ? "Possible match in " + possible.map(([id])=>cameraName(id)).join(", ") : "Searching all cameras"}</strong>
      {selectedId && <button className="text-button clear-target" onClick={() => void clearTarget()}>Choose someone else</button>}
    </div>

    <Diagnostics key={live ? "live" : "recorded"} live={live} running={running} count={files.length} hidden={calibration}/>
    <div className="workspace-layout">
      <div className="feed-area">
        <div className="panel-title"><div><h3>Camera feeds</h3><p>{selectedId ? "Blue is your person. Check green boxes before confirming." : "Choose an orange box to start following someone."}</p></div><span className="count-badge">{String(files.length).padStart(2,'0')} CAMERAS</span></div>
        <div className="feed-grid">{files.map((_,index) => { const i=index+1;
          const camera=cameraId(i), status=health[camera];
          const member=state?.target.memberships.find(m => m.camera_id===camera);
          const view=live && (!active || status?.state!=="live" || status.age_ms==null || status.age_ms>2500) ? undefined : state?.cameras[camera];
          const current=member && view?.tracks.find(t=>t.local_track_id===member.local_track_id);
          const suggestion=view?.tracks.find(t=>t.candidate_score!==undefined);
          return <article className="feed-card" key={camera}>
            <div className="feed-heading"><div className="feed-name"><span className="feed-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none"><rect x="3" y="6" width="12" height="12" rx="2"/><path d="m15 10 5-3v10l-5-3"/></svg></span><div><strong>Camera {String(i).padStart(2,"0")}</strong></div></div><span className={`feed-status ${view && !view.ended ? "has-feed" : ""}`}><span />{live ? (active ? status?.state || "Waiting" : "Stopped") : view?.ended ? "Ended" : view ? `${view.video_time_s.toFixed(1)}s` : "Waiting"}</span></div>
            {view ? <div className="feed-image" style={{display:"flex",justifyContent:"center"}}><div style={{position:"relative",height:"100%",aspectRatio:`${view.width}/${view.height}`,maxWidth:"100%"}}><img alt={camera + (live ? " live feed" : " recording")} src={`data:image/jpeg;base64,${view.image_base64}`} />
              {view.tracks.map(track => {
                const membership=state?.target.memberships.find(m => m.camera_id===camera && m.local_track_id===track.local_track_id);
                const selected=Boolean(membership);
                const match=Boolean(selectedId && !selected && track.candidate_score !== undefined);
                const label=selected ? (membership?.association_method === "operator-confirmed" ? "Confirmed" : "Following") : match ? "Possible match" : "";
                const [x1,y1,x2,y2]=track.bbox_xyxy;
                return <button key={track.local_track_id} disabled={selected} className={`detection-box ${selected ? "is-selected" : match ? "is-match" : ""}`} title={selected ? "Following this person" : selectedId ? "Confirm this is the same person" : "Follow this person"} aria-label={`${selectedId ? 'Confirm match for' : 'Select'} person ${track.local_track_id} in ${camera}`} onPointerDown={e => { if (e.isPrimary && e.button === 0 && !selected) void select(track); }} onClick={e => { if (e.detail === 0 && !selected) void select(track); }} style={{left:`${x1/view.width*100}%`,top:`${y1/view.height*100}%`,width:`${(x2-x1)/view.width*100}%`,height:`${(y2-y1)/view.height*100}%`}}>{label && <span style={{top:y1/view.height>.10 ? "-24px" : "100%",left:x1/view.width>.6 ? "auto" : 0,right:x1/view.width>.6 ? 0 : "auto"}}>{label}</span>}</button>;
              })}
            </div></div> : <div className="feed-empty"><span className="feed-empty-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none"><rect x="3" y="6" width="12" height="12" rx="2"/><path d="m15 10 5-3v10l-5-3"/></svg></span><strong>No video yet</strong><span>{live ? "Pair a phone and start streaming" : "Start playback to view this camera"}</span></div>}
            {live && view && selectedId && <div className="reid-status">
              {member && current ? <><span>{member.association_method==="reacquired" ? "Reacquired" : "Following"} · {state?.target.reference_count}/10 verified views</span>
                  {current.reference_available && <button type="button" className="text-button" onClick={()=>void addReference(current)}>Add verified view</button>}</> :
                member ? "Temporarily out of view. Checking for a return." : suggestion ?
                <span>Possible match · OSNet similarity {suggestion.candidate_score?.toFixed(2)}. Click the green box only if you recognize them.</span> :
                <span>Searching · {view.shadow_match?.reason || "Checking appearance"}</span>}
            </div>}
            {live && status && <div className="live-stats">{status.fps.toFixed(1)} fps · {status.dropped} dropped
              {view && <a href={API+"/api/live/frame/"+camera} download={camera+".jpg"}>Calibration frame</a>}
            </div>}
          </article>;
        })}</div>
      </div>

      <aside className="map-card">
        <div className="panel-title map-title"><div><h3>Floor map</h3><p>Selected person location</p></div><label className="map-import">
          {importing ? "Importing..." : "Import map"}
          <input type="file" multiple disabled={importing || (live && !active)}
            accept=".json,.svg,application/json,image/svg+xml" onChange={e => {
              const chosen = Array.from(e.target.files || []);
              e.target.value = "";
              if (chosen.length) void importFloor(chosen);
            }} />
        </label></div>
        <p className="map-guide">{live && !active ? "Start live tracking to import a map for this session." : "Select the calibration JSON and optional matching SVG together."}</p>
        <div className="map-result" role="status">{mapNotice}</div>
        <details className="map-check">
          <summary>{verified} / {files.length} cameras validated</summary>
          {files.map((_,i) => {
            const key = cameraId(i+1);
            return <p key={key}>Camera {i+1} · {floor?.validation_warnings?.[key] || floor?.cameras[key] || "No calibration"}</p>;
          })}
          {verified < files.length && <p>Use independent points in Calibration and import the updated export.</p>}
        </details>
        <div className="map-stage">
          {floor?.loaded && vertices.length >= 3 && spanX>0 && spanY>0 ? <svg viewBox="0 0 400 260" aria-label="Floor plan with selected target">
            {floor.floor_image_available ? <image href={API+calibrationPath+"/floor-image?v="+revision} x={(400-spanX*scale)/2} y={(260-spanY*scale)/2} width={spanX*scale} height={spanY*scale} preserveAspectRatio="none" /> : <polygon points={vertices.map(p => mapPoint(p[0],p[1])).join(" ")} fill="#3a4831" stroke="#b8c09d" strokeWidth="2" />}
            {marker && selectedId && <circle
              key={selectedId + marker.camera_id + (location ? "live" : estimate ? "estimate" : "last")}
              className="person-marker" r="6" fill="#3984ff" stroke="white" strokeWidth="1.6"
              opacity={location ? 1 : held ? .48 : estimate ? .75 : .48}
              style={{transform:"translate(" + mapPoint(marker.x_m,marker.y_m).split(",").join("px,") + "px)",
                transition:(location || estimate) && !marker.break_before && running ? "transform 110ms linear" : "none"}} /> }
          </svg> : <div className="map-empty">Import a floor map to get started</div>}
        </div>
        <div className="map-meta" aria-live="polite">{mapStatus}</div>
        <div className="map-hint"><p>{live && !selectedId ? "Use Calibration to validate the current phone positions before importing." : hint}</p></div>
      </aside>
    </div>
    <div className="workspace-footer"><span className={`footer-dot ${state?.error ? "is-error" : ""}`} /><span role="status">{state?.error ? `Error: ${state.error}` : message}</span><span className="footer-time" title={state?.time_quality || "Timing unknown"}>{!state?.time_quality ? "Timing unknown" : state.time_quality.includes("unverified") || state.time_quality.includes("not independently verified") ? "Timing unverified" : "Timing supplied"}</span></div>

    <details className="settings-panel"><summary><span>{live ? "Live tracking details" : "Playback settings"}</span><span className="settings-chevron" aria-hidden="true">&#8964;</span></summary>
      <div className="settings-content">
        <details className="validation-details"><summary>Matching and map details</summary>
        <p>{state?.target.reference_count || 0} verified views. Automatic handoff needs five, checked camera timing and consistent locations.</p>
        <p>{state?.position_reason}</p>
        <div className="map-calibration"><div><span>Camera calibration</span><strong>{verified} / {files.length} checked</strong></div><div className="calibration-chips">{files.map((_,index) => { const i=index+1; const value=floor?.cameras[cameraId(i)]; const ok=value?.startsWith("validated"); return <span className={ok ? "cal-chip is-verified" : "cal-chip"} key={i} title={value || "No calibration loaded"}>C{i}</span>; })}</div></div>
        {Object.entries(state?.cameras || {}).map(([camera,view]) => <div key={camera}><strong>{cameraName(camera)}</strong>
            {state?.target.global_track_id && view?.shadow_match?.reason && <small className="reference-action">Matching: {view.shadow_match.reason}</small>}
            {view?.tracks.filter(t => t.reference_available && state?.target.memberships.some(m => m.camera_id===camera && m.local_track_id===t.local_track_id)).map(t => <button className="text-button reference-action" key={`ref-${t.observation_id}`} onClick={() => void addReference(t)}>+ Add verified reference</button>)}
        </div>)}</details>{!live && <>
        <p role="status">{active ? "In use: " + trackerName(activeTracker) + ". Stop playback to change tracker or device. Resume keeps the same tracker." : "Next playback: " + trackerName(tracker) + ". Choose a tracker before starting."}</p>
        <div className="settings-section settings-inline"><label>Tracker<select disabled={active} value={activeTracker} onChange={e => setTracker(e.target.value)}><option value="botsort">BoT-SORT</option><option value="deepocsort">Deep OC-SORT</option><option value="bytetrack">ByteTrack</option></select></label><label>Device<select disabled={active} value={active && state?.device ? state.device : device} onChange={e => setDevice(e.target.value)}><option value="cpu">CPU</option><option value="cuda:0">NVIDIA GPU</option></select></label><label>Frame sampling (whole video)<select value={frameStride} onChange={e => setFrameStride(Number(e.target.value))}><option value={1}>Every frame</option><option value={5}>Preview: 1 in 5 frames</option><option value={10}>Faster: 1 in 10 frames</option></select></label><label>Start at (seconds)<input type="number" min="0" step="0.5" value={startTime} onChange={e => setStartTime(Number(e.target.value))} /></label><label className="file-control">Measured timing JSON<input type="file" accept=".json,application/json" onChange={e => { const file=e.target.files?.[0]; if (file) void file.text().then(text => { setTiming(JSON.parse(text)); setMessage("Timing loaded; alignment is still subject to verification."); }).catch(() => setMessage("Could not read timing JSON.")); }} /></label></div>
        </>}
      </div>
    </details>
  </section></>;
}

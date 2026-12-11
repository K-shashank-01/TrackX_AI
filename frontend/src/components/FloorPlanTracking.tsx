import { useEffect, useMemo, useRef, useState } from "react";
import { buildCleanRoute, type RouteGeometry } from "../services/cleanRoute";
import { buildPresentationPath } from "../services/presentationRoute";
import { PresentationLine } from "./PresentationLine";

const API_URL = "http://127.0.0.1:8000";
const WS_URL = "ws://127.0.0.1:8000/ws/events";

interface Camera { camera_id: string; name: string }
interface CalibrationPoint { video_x: number; video_y: number; map_x: number; map_y: number }
interface FloorPlan { image_url: string | null; image_name: string | null; camera_calibrations: Record<string, unknown>; rooms: { name?: string }[]; route_geometry?: RouteGeometry | null }
interface Position { global_track_id: string; camera_id: string; timestamp_utc: string; x: number | null; y: number | null; room?: string | null; tracking_status: string; lastSeenAt?: number; breakBefore?: boolean }

export function FloorPlanTracking({ cameras, recordedPlayback = false }: { cameras: Camera[]; recordedPlayback?: boolean }) {
  const [floorPlan, setFloorPlan] = useState<FloorPlan | null>(null);
  const [positions, setPositions] = useState<Record<string, Position>>({});
  const [trails, setTrails] = useState<Record<string, Position[]>>({});
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [showTrails, setShowTrails] = useState(true);
  const [routeMode, setRouteMode] = useState<"presentation" | "clean" | "raw">(recordedPlayback ? "raw" : "clean");
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [calibrationCamera, setCalibrationCamera] = useState("");
  const [points, setPoints] = useState<CalibrationPoint[]>([]);
  const [videoPoint, setVideoPoint] = useState({ x: "", y: "" });
  const [pendingMapPoint, setPendingMapPoint] = useState<{ x: number; y: number } | null>(null);
  const [notice, setNotice] = useState("");
  const dragStart = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null);
  const previousVisible = useRef<Set<string>>(new Set());

  const loadFloorPlan = async () => {
    const response = await fetch(`${API_URL}/api/floor-plan`);
    if (response.ok) setFloorPlan(await response.json());
  };

  useEffect(() => { loadFloorPlan().catch(() => setNotice("Floor-plan service is unavailable.")); }, []);
  useEffect(() => { if (!calibrationCamera && cameras[0]) setCalibrationCamera(cameras[0].camera_id); }, [cameras, calibrationCamera]);

  useEffect(() => {
    if (recordedPlayback) return;
    const socket = new WebSocket(WS_URL);
    socket.onmessage = ({ data }) => {
      const event = JSON.parse(data) as Position & { event_type?: string };
      if (event.event_type !== "floor_position" || typeof event.x !== "number" || typeof event.y !== "number") return;
      setPositions((current) => ({ ...current, [event.global_track_id]: event }));
      setTrails((current) => ({ ...current, [event.global_track_id]: [...(current[event.global_track_id] || []), event].slice(-100) }));
    };
    return () => socket.close();
  }, [recordedPlayback]);

  useEffect(() => {
    const reset = () => { setPositions({}); setTrails({}); setSelectedId(null); previousVisible.current = new Set(); };
    const update = (raw: Event) => {
      const { positions: items, observedIds, playbackTime } = (raw as CustomEvent<{ positions: Position[]; observedIds: string[]; playbackTime: number }>).detail;
      const now = playbackTime;
      const present = new Set(items.map((position) => position.global_track_id));
      const before = previousVisible.current;
      setPositions((current) => {
        const next: Record<string, Position> = {};
        items.forEach((position) => { next[position.global_track_id] = { ...position, lastSeenAt: now }; });
        Object.values(current).forEach((position) => {
          if (!present.has(position.global_track_id)) {
            const age = now - (position.lastSeenAt ?? now);
            next[position.global_track_id] = {
              ...position,
              tracking_status: observedIds.includes(position.global_track_id)
                ? "position unavailable"
                : age <= 3000 ? "last seen" : "lost",
            };
          }
        });
        return next;
      });
      setTrails((current) => {
        const next = { ...current };
        items.forEach((position) => {
          const history = next[position.global_track_id] || [];
          const previous = history[history.length - 1];
          if (!previous || previous.x !== position.x || previous.y !== position.y) next[position.global_track_id] = [...(history.length >= 1000 ? [history[0], ...history.slice(-998)] : history), { ...position, breakBefore: !before.has(position.global_track_id) || previous?.camera_id !== position.camera_id }];
        });
        return next;
      });
      previousVisible.current = present;
    };
    window.addEventListener("recorded-tracking-reset", reset);
    window.addEventListener("recorded-tracking-positions", update);
    return () => { window.removeEventListener("recorded-tracking-reset", reset); window.removeEventListener("recorded-tracking-positions", update); };
  }, []);

  const visiblePositions = useMemo(
    () => Object.values(positions).filter((position): position is Position & { x: number; y: number } => typeof position.x === "number" && typeof position.y === "number"),
    [positions],
  );

  const uploadFloorPlan = async (file: File) => {
    if (!file.type.match(/^image\/(png|jpeg|webp)$/)) {
      setNotice("Use PNG, JPEG, or WebP. Export a PowerPoint slide to an image before uploading.");
      return;
    }
    const contentBase64 = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result).split(",")[1]);
      reader.onerror = reject;
      reader.readAsDataURL(file);
    });
    const response = await fetch(`${API_URL}/api/floor-plan/upload`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ filename: file.name, content_type: file.type, content_base64: contentBase64 }) });
    if (!response.ok) throw new Error((await response.json()).detail || "Upload failed");
    const uploaded = await response.json();
    setFloorPlan({ ...uploaded, route_geometry: null });
    setNotice("Floor plan uploaded. Add four or more calibration pairs before positions can be shown.");
  };

  const addCalibrationPoint = () => {
    if (!pendingMapPoint || !videoPoint.x || !videoPoint.y) { setNotice("Click the map, then enter the matching video-frame pixel point."); return; }
    setPoints((current) => [...current, { video_x: Number(videoPoint.x), video_y: Number(videoPoint.y), map_x: pendingMapPoint.x, map_y: pendingMapPoint.y }]);
    setVideoPoint({ x: "", y: "" }); setPendingMapPoint(null);
  };

  const saveCalibration = async () => {
    if (points.length < 4) { setNotice("Four point pairs are required for a reliable homography."); return; }
    const response = await fetch(`${API_URL}/api/floor-plan/calibrations`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ camera_id: calibrationCamera, reference_points: points }) });
    const payload = await response.json();
    if (!response.ok) { setNotice(payload.detail || "Calibration could not be saved."); return; }
    setFloorPlan(payload); setPoints([]); setNotice(`Calibration saved for ${calibrationCamera}.`);
  };

  const selectMapPoint = (event: React.MouseEvent<HTMLImageElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    setPendingMapPoint({ x: Math.max(0, Math.min(1000, ((event.clientX - box.left) / box.width) * 1000)), y: Math.max(0, Math.min(1000, ((event.clientY - box.top) / box.height) * 1000)) });
  };

  return <section className="floor-plan-panel">
    <div className="section-heading"><div><h3>Calibrated Floor-Plan Map</h3><p>{routeMode === "presentation" ? "Illustrative wall-aware route to the farthest mapped point; not the exact observed path." : routeMode === "clean" ? "Clean route: solid lines simplify observations; dashed links are estimated, not observed." : "Raw sampled positions; gaps indicate unavailable observations."}</p></div><label className="map-upload">Upload floor plan<input type="file" accept="image/png,image/jpeg,image/webp" onChange={(event) => event.target.files?.[0] && uploadFloorPlan(event.target.files[0]).catch((error: Error) => setNotice(error.message))} /></label></div>
    <p className="floor-plan-notice">The current backend uses image-relative coordinates (0–1000), not measured metres. Do not interpret map distances as physical measurements.</p>
    {routeMode === "presentation" && !floorPlan?.route_geometry && <p className="floor-plan-notice">Wall geometry unavailable. Restart the backend to load the bundled floor plan; presentation routes are hidden until geometry is available.</p>}
    {notice && <p className="floor-plan-notice">{notice}</p>}
    <div className="floor-plan-toolbar"><button onClick={() => setZoom((value) => Math.min(2.5, value + .2))}>+</button><button onClick={() => setZoom((value) => Math.max(.6, value - .2))}>−</button><button onClick={() => { setZoom(1); setPan({ x: 0, y: 0 }); }}>Reset view</button><button onClick={() => setShowTrails((value) => !value)}>{showTrails ? "Hide trails" : "Show trails"}</button><button onClick={() => setRouteMode((mode) => mode === "presentation" ? "clean" : mode === "clean" ? "raw" : "presentation")}>{routeMode === "presentation" ? "Show clean route" : routeMode === "clean" ? "Show raw trail" : "Show presentation line"}</button><button onClick={() => setTrails({})}>Clear trails</button></div>
    <div className="floor-plan-viewport" onWheel={(event) => { event.preventDefault(); setZoom((value) => Math.max(.6, Math.min(2.5, value + (event.deltaY < 0 ? .1 : -.1)))); }} onPointerDown={(event) => { dragStart.current = { x: event.clientX, y: event.clientY, panX: pan.x, panY: pan.y }; }} onPointerMove={(event) => { if (dragStart.current) setPan({ x: dragStart.current.panX + event.clientX - dragStart.current.x, y: dragStart.current.panY + event.clientY - dragStart.current.y }); }} onPointerUp={() => { dragStart.current = null; }}>
      {floorPlan?.image_url ? <div className="floor-plan-canvas" style={{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})` }}>
        <img src={`${API_URL}${floorPlan.image_url}`} alt={floorPlan.image_name || "Uploaded building floor plan"} onClick={selectMapPoint} draggable={false} />
        {pendingMapPoint && <span className="calibration-pin" style={{ left: `${pendingMapPoint.x / 10}%`, top: `${pendingMapPoint.y / 10}%` }} />}
        {showTrails && Object.entries(trails).filter(([id]) => !selectedId || id === selectedId).map(([id, history]) => {
          if (routeMode === "presentation") {
            const route = buildPresentationPath(history, floorPlan?.route_geometry);
            return route ? <svg className="trail-layer" key={id} viewBox="0 0 1000 1000" preserveAspectRatio="none"><PresentationLine points={route} /></svg> : null;
          }
          if (routeMode === "clean") {
            const lines = buildCleanRoute(history, floorPlan?.route_geometry || undefined);
            return <svg className="trail-layer" key={id} viewBox="0 0 1000 1000" preserveAspectRatio="none">{lines.map((line, index) => <polyline key={index} className={line.estimated ? "clean-route clean-route--estimated" : "clean-route"} points={line.points.map((point) => `${point.x},${point.y}`).join(" ")} />)}</svg>;
          }
          const segments: string[][] = [];
          history.forEach((point) => {
            if (typeof point.x !== "number" || typeof point.y !== "number") return;
            if (!segments.length || point.breakBefore) segments.push([]);
            segments[segments.length - 1].push(`${point.x / 10},${point.y / 10}`);
          });
          return <svg className="trail-layer" key={id} viewBox="0 0 100 100" preserveAspectRatio="none">{segments.map((points, index) => <polyline key={index} className={id === selectedId ? "trail selected-trail" : "trail"} points={points.join(" ")} />)}</svg>;
        })}
        {visiblePositions.filter((position) => !selectedId || selectedId === position.global_track_id).map((position) => {
          const unavailable = position.tracking_status === "last seen" || position.tracking_status === "position unavailable" || position.tracking_status === "lost";
          return <button key={`${position.global_track_id}:${position.camera_id}`} className={`person-marker${selectedId === position.global_track_id ? " person-marker--selected" : ""}`} style={{ left: `${position.x / 10}%`, top: `${position.y / 10}%`, opacity: unavailable ? .55 : 1 }} onClick={(event) => { event.stopPropagation(); setSelectedId(position.global_track_id); }} title={`${position.global_track_id}${position.room ? ` — ${position.room}` : ""}`}><span>●</span><small>{position.global_track_id}{position.tracking_status === "lost" ? " · lost (last known)" : unavailable ? " · last seen" : ""}</small></button>;
        })}
      </div> : <div className="floor-plan-empty">Upload the actual floor-plan image to begin calibration and live tracking.</div>}
    </div>
    <div className="calibration-panel"><div><strong>Camera calibration</strong><p>Click the same physical reference point on this map and enter its pixel coordinate from that camera’s video frame. Four non-collinear pairs are required.</p></div><select value={calibrationCamera} onChange={(event) => setCalibrationCamera(event.target.value)}>{cameras.map((camera) => <option key={camera.camera_id} value={camera.camera_id}>{camera.camera_id} — {camera.name}</option>)}</select><input value={videoPoint.x} onChange={(event) => setVideoPoint({ ...videoPoint, x: event.target.value })} placeholder="Video X px" type="number" /><input value={videoPoint.y} onChange={(event) => setVideoPoint({ ...videoPoint, y: event.target.value })} placeholder="Video Y px" type="number" /><button onClick={addCalibrationPoint}>Add pair ({points.length})</button><button onClick={saveCalibration}>Save calibration</button></div>
    {selectedId && <div className="selected-location"><strong>{selectedId}</strong> · {positions[selectedId]?.tracking_status === "last seen" || positions[selectedId]?.tracking_status === "position unavailable" || positions[selectedId]?.tracking_status === "lost" ? "Last known — current position unavailable" : positions[selectedId]?.room || "Approximate mapped location"} · {positions[selectedId]?.camera_id || "not currently located"}{typeof positions[selectedId]?.lastSeenAt === "number" ? ` · last observed at replay t+${positions[selectedId].lastSeenAt.toFixed(1)} s` : ""} <button onClick={() => setSelectedId(null)}>Show all people</button></div>}
  </section>;
}

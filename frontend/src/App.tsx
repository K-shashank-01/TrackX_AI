import { useEffect, useState } from "react";
import "./style.css";
import { FloorPlanTracking } from "./components/FloorPlanTracking";
import { RunPlayback } from "./components/RunPlayback";

interface Camera { camera_id: string; name: string; location: string; status: string }
interface TrackingEvent { event_type: string; camera_id?: string; global_track_id?: string; status?: string }
const API_URL = "http://127.0.0.1:8000";

function App() {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [events, setEvents] = useState<TrackingEvent[]>([]);
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    let mounted = true;
    async function loadDashboard() {
      try {
        const [cameraResponse,eventResponse] = await Promise.all([fetch(`${API_URL}/api/cameras`),fetch(`${API_URL}/api/events`)]);
        if (!cameraResponse.ok || !eventResponse.ok) throw new Error("Backend unavailable");
        const [cameraData,eventData] = await Promise.all([cameraResponse.json(),eventResponse.json()]);
        if (mounted) { setCameras(cameraData.cameras); setEvents(eventData.events); setConnected(true); }
      } catch { if (mounted) setConnected(false); }
    }
    void loadDashboard();
    const interval=window.setInterval(loadDashboard,5000);
    return () => { mounted=false; window.clearInterval(interval); };
  }, []);

  return <div className="app">
    <header className="topbar"><div className="brand"><span className="brand-icon">TX</span><div><h1>TrackX <span>AI</span></h1><p>MULTI-CAMERA TRACKING</p></div></div><div className="topbar-right"><span className={`connection-pill ${connected ? "connected" : ""}`}><span />{connected ? "System connected" : "System offline"}</span></div></header>
    <main className="dashboard">

      <RunPlayback />
      <div className="secondary-sections"><details className="secondary-panel"><summary>Advanced floor settings <span>+</span></summary><FloorPlanTracking cameras={cameras} recordedPlayback /></details>
        <details className="secondary-panel"><summary>Recent events <span>{events.length}</span></summary><div className="event-list">{events.length ? events.slice().reverse().slice(0,20).map((event,index) => <div className="event-row" key={index}><span className="event-dot"/><strong>{event.event_type.replace(/_/g," ")}</strong><span>{event.global_track_id || event.camera_id || "Tracking event"}{event.status ? ` · ${event.status}` : ""}</span></div>) : <p>No tracking events yet.</p>}</div></details></div>
    </main>
    <footer className="app-footer"><span>TRACKX AI</span><span>Multi-camera tracking workspace</span></footer>
  </div>;
}

export default App;

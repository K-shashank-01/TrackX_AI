
import { useEffect, useState } from "react";
import "./style.css";
import { FloorPlanTracking } from "./components/FloorPlanTracking";
import { RunPlayback } from "./components/RunPlayback";

interface Camera {
  camera_id: string;
  name: string;
  location: string;
  status: string;
}

interface TrackingEvent {
  event_type: string;
  camera_id?: string;
  global_track_id?: string;
  timestamp_utc?: string;
  status?: string;
  reason?: string;
}

const API_URL = "http://127.0.0.1:8000";

function App() {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [events, setEvents] = useState<TrackingEvent[]>([]);
  const [activeTracks, setActiveTracks] = useState<unknown[]>([]);
  const [loading, setLoading] = useState(true);
  const [isBackendConnected, setIsBackendConnected] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    async function loadDashboard() {
      try {
        const [cameraResponse, eventResponse, trackResponse] =
          await Promise.all([
            fetch(`${API_URL}/api/cameras`),
            fetch(`${API_URL}/api/events`),
            fetch(`${API_URL}/api/tracks/active`),
          ]);

        if (!cameraResponse.ok || !eventResponse.ok || !trackResponse.ok) {
          throw new Error("Backend returned an unsuccessful response");
        }

        const cameraData = await cameraResponse.json();
        const eventData = await eventResponse.json();
        const trackData = await trackResponse.json();

        setCameras(cameraData.cameras);
        setEvents(eventData.events);
        setActiveTracks(trackData.tracks);
        setIsBackendConnected(true);
        setError("");
      } catch (err) {
        setIsBackendConnected(false);
        setError(
          err instanceof Error ? err.message : "Unable to connect to backend"
        );
      } finally {
        setLoading(false);
      }
    }

    loadDashboard();
    const interval = window.setInterval(loadDashboard, 5000);

    return () => window.clearInterval(interval);
  }, []);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="brand-icon">TX</span>
          <div>
            <h1>TrackX AI</h1>
            <p>Intelligent Multi-Camera Tracking</p>
          </div>
        </div>

        <div
          className={`system-status${isBackendConnected ? "" : " system-status--offline"}`}
        >
          <span
            className={`status-dot${isBackendConnected ? "" : " status-dot--offline"}`}
          ></span>
          {isBackendConnected ? "BACKEND CONNECTED" : "BACKEND DISCONNECTED"}
        </div>
      </header>

      <main className="dashboard">
        <section className="welcome">
          <div>
            <p className="eyebrow">SURVEILLANCE OVERVIEW</p>
            <h2>Live Monitoring Dashboard</h2>
            <p>
              Monitor camera feeds and track movement across connected
              locations.
            </p>
          </div>
          <span className="live-label">● LIVE MONITORING</span>
        </section>

        {error && (
          <div className="empty-events">
            Backend connection error: {error}
          </div>
        )}

        <section className="stats">
          <div className="stat-card">
            <span>Configured Cameras</span>
            <strong>{loading ? "--" : cameras.length}</strong>
            <small>Loaded from FastAPI</small>
          </div>

          <div className="stat-card">
            <span>Active Tracks</span>
            <strong>{loading ? "--" : activeTracks.length}</strong>
            <small>People currently detected</small>
          </div>

          <div className="stat-card">
            <span>Tracking Events</span>
            <strong>{loading ? "--" : events.length}</strong>
            <small>Events received from backend</small>
          </div>
        </section>

        <section className="section-heading">
          <div>
            <h3>Camera Network</h3>
            <p>Camera information from backend</p>
          </div>
          <span className="camera-count">
            {cameras.length} CAMERAS
          </span>
        </section>

        <section className="camera-grid">
          {loading ? (
            <p>Loading cameras...</p>
          ) : cameras.length === 0 ? (
            <p>No cameras configured.</p>
          ) : (
            cameras.map((camera) => (
              <div className="camera-card" key={camera.camera_id}>
                <div className="camera-preview">
                  <span className="preview-icon">▣</span>
                  <span>{camera.location}</span>
                  <span className="offline-label">
                    {camera.status.toUpperCase()}
                  </span>
                </div>

                <div className="camera-info">
                  <div>
                    <strong>{camera.camera_id}</strong>
                    <small>{camera.name}</small>
                  </div>
                  <span className="offline-dot">{camera.status}</span>
                </div>
              </div>
            ))
          )}
        </section>

        <RunPlayback />
        <details><summary>Legacy floor-plan calibration</summary><FloorPlanTracking cameras={cameras} recordedPlayback /></details>

        <section className="events-panel">
          <div className="section-heading">
            <div>
              <h3>Recent Tracking Events</h3>
              <p>Events retrieved from FastAPI</p>
            </div>
          </div>

          {events.length === 0 ? (
            <div className="empty-events">
              No tracking events yet. Events will appear when observations
              are received.
            </div>
          ) : (
            events.slice().reverse().map((event, index) => (
              <div className="empty-events" key={index}>
                <strong>{event.event_type}</strong>
                {" — "}
                {event.global_track_id || event.camera_id || "Tracking event"}
                {event.status ? ` (${event.status})` : ""}
              </div>
            ))
          )}
        </section>
      </main>
    </div>
  );
}

export default App;

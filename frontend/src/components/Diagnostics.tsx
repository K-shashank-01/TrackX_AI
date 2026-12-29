import { useEffect, useState } from "react";
import "./diagnostics.css";

const api = "http://127.0.0.1:8000/api/diagnostics";
type Value = number | null;
type Timing = { p50: Value; p95: Value };
type Camera = {
  state:string; input_fps:Value; ai_fps:Value; dropped:number; reconnects:number; jitter_ms:Value;
  decode_ms:Timing; track_ms:Timing; reid_ms:Timing; latency_ms:Timing;
};
type Calibration = {
  status:"validated"|"missing"|"unverified"|"warning"; reason:string; points:number;
  validation_points:number; p95_m:Value; coverage_pct:Value;
};
interface Snapshot {
  active:boolean;
  hardware:Record<string, Value>;
  metrics:{elapsed_s:number; frames:number; ai_fps:Value; batch_size:Value; detect_ms:Timing; latency_ms:Timing; cameras:Record<string,Camera>};
  benchmark:{state:"idle"|"running"|"complete"; elapsed_s:number; frames:number; mode:string|null};
  calibration:{loaded:boolean; geometry:string; cameras:Record<string,Calibration>};
}
type Props = {live:boolean; running:boolean; count:number; hidden:boolean};

function fmt(n:Value, unit="", digits=1) {
  return n == null ? "—" : n.toFixed(digits) + unit;
}
function memory(used:Value, total:Value) {
  return used == null ? "—" : fmt(used,"",0)+" / "+fmt(total," MiB",0);
}
function pair(t:Timing) {
  return t?.p50 == null ? "—" : fmt(t.p50)+" / "+fmt(t.p95);
}
function cameraName(id:string) {
  return id.replace("CAM_", "Camera ");
}

export function Diagnostics({live,running,count,hidden}:Props) {
  const [open,setOpen] = useState(false);
  const [data,setData] = useState<Snapshot>();
  const [busy,setBusy] = useState(false);
  const [offline,setOffline] = useState(false);
  const [error,setError] = useState("");

  useEffect(()=>{
    if (!open || hidden || busy) return;
    let done=false, timer:number;
    async function refresh() {
      try {
        const endpoint = api + "?mode=" + (live ? "live" : "recorded") + "&count=" + count;
        const res = await fetch(endpoint,{cache:"no-store",signal:AbortSignal.timeout(5000)});
        if (!res.ok) throw Error();
        const snapshot = await res.json();
        if (!done) { setData(snapshot); setOffline(false); }
      } catch {
        if (!done) setOffline(true);
      }
      if (!done) timer=window.setTimeout(refresh,document.hidden ? 6000 : 1500);
    }
    void refresh();
    return ()=>{ done=true; window.clearTimeout(timer); };
  },[open,hidden,busy,live,count]);

  async function command(action:"start"|"stop"|"reset") {
    if (action==="reset" && !window.confirm("Clear the metrics and benchmark report? Tracking and calibration will continue unchanged.")) return;
    if (action==="start" && data?.benchmark.state==="complete" && !window.confirm("Replace the saved benchmark? Export it first if you need a copy.")) return;
    setBusy(true);
    setError("");
    try {
      const res=await fetch(api+"/"+action,{method:"POST",headers:{"Content-Type":"application/json"},body:"{}",signal:AbortSignal.timeout(8000)});
      if (!res.ok) {
        const result=await res.json();
        throw Error(typeof result.detail==="string" ? result.detail : "The benchmark request failed.");
      }
      setData(undefined);
    } catch (e) { setError(e instanceof Error ? e.message : "Check your backend connection."); }
    finally { setBusy(false); }
  }

  const b=data?.benchmark;
  const recording=b?.state==="running";
  return <details className="diagnostics" onToggle={e=>setOpen(e.currentTarget.open)}>
    <summary>System diagnostics <span>Performance · Benchmark · Calibration health</span></summary>
    {open && <div className="diag-body">
      {offline && <p role="alert">Diagnostics unavailable. Retrying automatically.</p>}
      {error && <p role="alert">{error}</p>}
      {!offline && (!data || !b ? <p role="status">Loading diagnostics…</p> : <>
        <div className="diag-tools">
          <div><strong>{recording ? "Benchmark in progress" : b.state==="complete" ? "Benchmark complete" : "Benchmark"}</strong>
            <p>{b.state!=="idle" ? [b.mode, fmt(b.elapsed_s," s"), b.frames+" frames"].join(" · ") :
              running && data.active ? "Start after the cameras have warmed up." : "Start or resume tracking to benchmark."}</p>
          </div>
          <button className="button button-primary" disabled={busy || (!recording && (!running || !data.active))}
            onClick={()=>void command(recording ? "stop" : "start")}>{recording ? "Stop benchmark" : "Start benchmark"}</button>
          {b.state==="complete" && !busy && <a className="button button-secondary" href={api+"/report"} download>Export JSON</a>}
          <button className="button button-quiet" disabled={busy || recording} onClick={()=>void command("reset")}>Reset metrics</button>
        </div>
        <Readings data={data} live={live}/>
      </>)}
    </div>}
  </details>;
}

function Readings({data,live}:{data:Snapshot;live:boolean}) {
  const {hardware:h, metrics:m, calibration:floor}=data;
  const readings = [
    ["GPU load",fmt(h.gpu_pct,"%",0)], ["GPU temperature",fmt(h.gpu_c," °C",0)],
    ["GPU memory",memory(h.vram_mb,h.vram_total_mb)], ["CPU load",fmt(h.cpu_pct,"%",0)],
    ["RAM",memory(h.ram_mb,h.ram_total_mb)], ["Combined AI FPS",fmt(m.ai_fps)],
    ["Mean batch size",fmt(m.batch_size)], ["Frames processed",m.frames], ["Elapsed",fmt(m.elapsed_s," s")],
    ["Detection / batch",pair(m.detect_ms)], ["Latency",pair(m.latency_ms)]
  ];
  return <>
    <dl className="diag-values">{readings.map(([label,value])=><div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
    <p>FPS covers {data.active ? "the last five seconds" : "the session"}. Counts and timings cover the session since start or reset, independently of the benchmark.</p>
    <p>Times show median / P95 in milliseconds. Latency covers {live ? "decoded arrival to preview creation" : "frame processing"}.
      {" "}A dash means unavailable or no samples yet.</p>
    <div className="diag-scroll" role="region" aria-label="Camera performance" tabIndex={0}>
      <table><thead><tr><th>Camera</th><th>State</th><th>Input FPS</th><th>AI FPS</th>
        {live && <><th>Dropped</th><th>Reconnects</th><th>Jitter (ms)</th></>}
        <th>Decode</th><th>Tracking</th><th>ReID</th><th>Latency</th></tr></thead>
        <tbody>{Object.entries(m.cameras).map(([id,c])=><tr key={id}>
          <th scope="row">{cameraName(id)}</th><td>{c.state}</td><td>{fmt(c.input_fps)}</td><td>{fmt(c.ai_fps)}</td>
          {live && <><td>{c.dropped}</td><td>{c.reconnects}</td><td>{fmt(c.jitter_ms)}</td></>}
          <td>{pair(c.decode_ms)}</td><td>{pair(c.track_ms)}</td><td>{pair(c.reid_ms)}</td><td>{pair(c.latency_ms)}</td>
        </tr>)}</tbody>
      </table>
    </div>
    <p>Tracking may include detection and appearance matching. ReID shows separate appearance samples.
      {live && " Jitter measures variation in frame arrival intervals."}</p>
    <h3>Calibration health</h3>
    <p>{floor.loaded ? "Floor geometry · " + floor.geometry : "Import a calibration JSON from the floor map panel."}</p>
    <div className="diag-checks">{Object.entries(floor.cameras).map(([id,c])=><article key={id}>
      <strong>{cameraName(id)} <span data-state={c.status}>{c.status}</span></strong>
      <p>{c.points} fit pairs · {c.validation_points} validation pairs</p>
      <p>P95 error {fmt(c.p95_m," m",3)} · Image coverage {fmt(c.coverage_pct,"%",1)}</p>
      <p>{c.reason}</p>
    </article>)}</div>
  </>;
}

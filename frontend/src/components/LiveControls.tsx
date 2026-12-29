import { useEffect, useState } from "react";
import { QRCodeSVG } from "qrcode.react";

const api = "http://127.0.0.1:8000/api/live";
type CameraHealth = { state:string; fps:number; age_ms:number|null; dropped:number };
type Invite = { url:string; expires:number };

export function useLiveHealth(live:boolean) {
  const [health,setHealth] = useState<Record<string,CameraHealth>>({});
  useEffect(() => {
    if (!live) { setHealth({}); return; }
    let done = false, timer:number;
    async function poll() {
      try {
        const response = await fetch(api + "/status", {signal:AbortSignal.timeout(3500)});
        if (!response.ok) throw Error();
        const status = await response.json();
        if (!done) setHealth(status.active ? status.cameras : {});
      } catch { if (!done) setHealth({}); }
      if (!done) timer = window.setTimeout(poll,1000);
    }
    void poll();
    return () => { done=true; clearTimeout(timer); };
  },[live]);
  return health;
}

export function LiveControls({active,start,count,onCountChange}:{active:boolean; start:()=>Promise<void>; count:number; onCountChange:(n:number)=>void}) {
  const [enabled,setEnabled] = useState<boolean>();
  const [camera,setCamera] = useState("CAM_01");
  const [name,setName] = useState("");
  const [invite,setInvite] = useState<Invite>();
  const [notice,setNotice] = useState("");
  const [busy,setBusy] = useState(false);
  const [now,setNow] = useState(Date.now);
  useEffect(() => {
    let done = false, timer: number;
    async function checkGateway() {
      let ready = false;
      try {
        const response = await fetch(api+"/config", {signal:AbortSignal.timeout(3500)});
        ready = response.ok && Boolean((await response.json()).enabled);
      } catch { /* The gateway may still be starting. */ }
      if (!done) {
        setEnabled(ready);
        timer = window.setTimeout(checkGateway, ready ? 10000 : 2500);
      }
    }
    void checkGateway();
    return () => { done = true; clearTimeout(timer); };
  },[]);
  useEffect(() => {
    if (!invite) return;
    const timer = window.setInterval(()=>{
      setNow(Date.now());
      if (Date.now() >= invite.expires) { setInvite(undefined); setNotice("Code expired. Generate a new one to pair."); }
    },500);
    return ()=>clearInterval(timer);
  },[invite]);
  async function manage(action:"pair"|"revoke") {
    if (action==="pair" && !confirm("Pairing a phone will disconnect any existing phone in "+camera+". Continue?")) return;
    setBusy(true); setNotice(""); setInvite(undefined);
    try {
      const r = await fetch(api+"/"+action,{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify(action==="pair" ? {camera,name:name.trim() || camera} : {camera})});
      const result = await r.json();
      if (!r.ok) throw Error(typeof result.detail==="string" ? result.detail : "Check the camera name and try again.");
      if (action==="pair") {
        setNow(Date.now());
        setInvite({url:result.url,expires:Date.now()+result.expires_in*1000});
      } else setNotice("Camera access revoked.");
    } catch (e) { setNotice(e instanceof Error ? e.message : "Unable to update camera."); }
    finally { setBusy(false); }
  }
  return <div className="live-tools">
    <label className="live-count">Live cameras
      <select aria-label="Live camera count" value={count} disabled={active || busy}
        onChange={e=>{
          const next=Number(e.target.value);
          onCountChange(next);
          if (Number(camera.slice(-2)) > next) { setCamera("CAM_01"); setName(""); }
          setInvite(undefined);
          setNotice(next < count ? "Stop streaming on unused phones. Changing the count only changes tracking." : "");
        }}>
        {[1,2,3].map(n=><option key={n} value={n}>{n} {n===1 ? "camera" : "cameras"}</option>)}
      </select>
    </label>
    {active && <span>Stop tracking to change the camera count.</span>}
    {!active && <button className="button button-primary" disabled={busy || !enabled} onClick={async()=>{
      setBusy(true);
      try { await start(); } finally { setBusy(false); }
    }}>Start live tracking</button>}
    {enabled===false ? <span>Waiting for the camera gateway. Check live startup if this persists.</span> :
      enabled===undefined ? <span>Checking gateway…</span> :
      <form onSubmit={e=>{e.preventDefault(); void manage("pair");}}>
        <select aria-label="Camera slot" value={camera} disabled={busy} onChange={e=>{
          setCamera(e.target.value); setName(""); setInvite(undefined); setNotice("");
        }}>{[1,2,3].slice(0,count).map(i=><option key={i} value={"CAM_0"+i}>Camera {i}</option>)}</select>
        <input aria-label="Camera name" value={name} placeholder="Name e.g. Entrance" maxLength={32} disabled={busy}
          onChange={e=>{setName(e.target.value); setInvite(undefined);}}/>
        <button className="button button-secondary" disabled={busy}>Pair phone</button>
        <button className="button button-quiet" type="button" disabled={busy}
          onClick={()=>{if (confirm("Revoke access for "+camera+"?")) void manage("revoke");}}>Revoke access</button>
      </form>}
    {invite && <div className="live-invite">
      <QRCodeSVG value={invite.url} size={200} marginSize={4} title="Private phone pairing code"/>
      <div><strong>Scan with your phone on the same Wi-Fi</strong>
        <p>Allow camera access and tap Start streaming. Keep the page open.</p>
        <p>Single use · expires in {Math.max(0,Math.ceil((invite.expires-now)/1000))} s</p>
        <button className="button button-quiet" onClick={()=>setInvite(undefined)}>Hide code</button>
      </div>
    </div>}
    <span role="status">{notice}</span>
  </div>;
}

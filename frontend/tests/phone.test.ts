import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import { setImmediate as tick } from "node:timers/promises";

const page = readFileSync(new URL("../../camera-client/index.html",import.meta.url),"utf8");
const script = page.split("<script>")[1].split("</script>")[0];

test("phone pairs before capture, publishes video only, retries and releases camera on stop",async()=>{
  const elements:any = {};
  const calls:string[] = [];
  let closed = false;
  let retry:()=>void = ()=>assert.fail("No retry scheduled");
  class Peer {
    iceGatheringState="complete";
    connectionState="connected";
    localDescription={sdp:"offer"};
    onconnectionstatechange=()=>{};
    addEventListener(){}
    removeEventListener(){}
    addTransceiver(){ return {}; }
    createOffer(){}
    setLocalDescription(){}
    setRemoteDescription(){ this.onconnectionstatechange(); }
    close(){}
  }
  const context = {
    document:{
      getElementById:(id:string)=>elements[id]??={toggleAttribute(){}},
      querySelector:()=>({})
    },
    window:{isSecureContext:true,RTCPeerConnection:Peer,addEventListener(){}},
    history:{replaceState(){}},location:{hash:"#code"},
    navigator:{mediaDevices:{getUserMedia(options:any){
      assert.equal(options.audio,false);
      calls.push("capture");
      return {getVideoTracks:()=>[{getSettings:()=>({width:1280,height:720})}],getTracks:()=>[{stop(){closed=true;}}]};
    }}},
    RTCPeerConnection:Peer,RTCRtpSender:{},AbortSignal,
    setTimeout:(fn:()=>void,ms:number)=>{if(ms===2000) retry=fn;},clearTimeout(){},
    fetch:async(path:string,options:any)=>{
      calls.push(options.method+" "+path);
      if(path==="/pair") return {ok:true,json:()=>({token:"session",camera:"CAM_01",name:"Entry"})};
      assert.equal(options.headers.Authorization,"Bearer session");
      return {ok:calls.length>3,text:()=>"answer"};
    }
  };
  runInNewContext(script,context);
  await tick();
  assert.deepEqual(calls,["POST /pair"]);
  await elements.start.onclick();
  await tick();
  retry();
  await tick();
  assert.match(elements.status.textContent,/Streaming to laptop/);
  elements.stop.onclick();
  assert.equal(closed,true);
  assert.deepEqual(calls,["POST /pair","capture","POST /whip","POST /whip","DELETE /whip"]);
});

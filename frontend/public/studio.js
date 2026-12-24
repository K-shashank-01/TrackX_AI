// This classic script shares the standalone v5 editor's camera slots and solver.
(() => {
  document.querySelector(".hero h1").textContent = "Calibration studio";
  document.querySelector(".hero p").textContent =
    "Apply the floor drawing, then match at least four landmarks per camera. Check each matrix with two different points inside the coverage area. Import the exported JSON in Recorded or Live.";
  $("upload").setAttribute("aria-label", "Upload camera frame");
  $("cam").setAttribute("aria-label", "Camera slot");
  const capture = document.createElement("button");
  capture.id = "capture";
  capture.textContent = "Use dashboard frame";
  const note = document.createElement("span");
  note.id = "capture-note";
  note.setAttribute("role", "status");
  $("upload").after(capture, note);
  $("cam").addEventListener("change", () => { note.textContent = ""; });
  capture.onclick = async () => {
    const slot = cur();
    const camera = "CAM_" + String(idx + 1).padStart(2, "0");
    capture.disabled = true;
    note.textContent = "Reading " + camera + "…";
    try {
      const api = "http://127.0.0.1:8000/api";
      const response = await fetch(api + "/playback", { cache: "no-store", signal: AbortSignal.timeout(5000) });
      if (!response.ok) throw Error("The dashboard is unavailable.");
      const state = await response.json();
      const image = new Image();
      if (state.mode === "live") {
        const fresh = await fetch(api + "/live/frame/" + camera, {
          cache: "no-store", signal: AbortSignal.timeout(5000),
        });
        if (!fresh.ok) throw Error("No fresh frame. Check the live camera and try again.");
        const url = URL.createObjectURL(await fresh.blob());
        try {
          image.src = url;
          await image.decode();
        } finally {
          URL.revokeObjectURL(url);
        }
      } else {
        const frame = state.cameras?.[camera];
        if (!frame?.image_base64) throw Error("Start playback for this camera or upload a frame.");
        image.src = "data:image/jpeg;base64," + frame.image_base64;
        await image.decode();
      }
      if (slot !== cur()) return;
      note.textContent = "";
      if (slot.img && !confirm("Replace this frame and clear its calibration and validation points?")) return;
      Object.assign(slot, { img: image, a: [], b: [], H: null, va: [], vb: [], cov: [], closed: false });
      probe = null;
      $("upload").value = "";
      $("result").textContent = "";
      draw();
      note.textContent = camera + " · " + state.mode + " · " + image.naturalWidth + " × " + image.naturalHeight;
    } catch (error) {
      if (cur() === slot) note.textContent = error.message;
    } finally {
      capture.disabled = false;
    }
  };

  const download = $("export").onclick;
  $("export").onclick = () => {
    const incomplete = C.findIndex(c => c.img && (!c.H || c.a.length !== c.b.length || c.va.length !== c.vb.length));
    if (incomplete >= 0) {
      alert("Camera " + (incomplete + 1) + " needs complete pairs and a calculated matrix.");
      return;
    }
    if (C.some(c => c.H && c.va.length < 2) &&
        !confirm("Some cameras lack two independent validation pairs. Their locations will stay hidden until validated. Export anyway?")) return;
    download();
  };
  // A hidden workspace can have zero width while another tab is active.
  new ResizeObserver(() => {
    if ($("editor").clientWidth > 0) { fitView(); paint(); draw(); }
  }).observe($("editor"));
})();

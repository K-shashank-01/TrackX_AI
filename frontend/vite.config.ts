import { defineConfig, type Plugin } from "vite";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import react from "@vitejs/plugin-react";

// Keep the operator's standalone studio as the single source for the map
// editor, homography solver and export format. Serve only this specific file.
function calibrationStudio(): Plugin {
  const file = resolve(__dirname, "../trackvision_calibration_v5.html");
  function render() {
    return readFileSync(file, "utf8")
      .replaceAll("TrackVision", "TrackX")
      .replace("</head>", '<link rel="stylesheet" href="/studio.css"></head>')
      .replace("</body>", '<script src="/studio.js"></script></body>');
  }
  return {
    name: "trackx-calibration",
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        if (req.url?.split("?")[0] !== "/calibration.html") return next();
        res.setHeader("Content-Type", "text/html; charset=utf-8");
        res.setHeader("Cache-Control", "no-store");
        res.end(render());
      });
    },
    generateBundle() {
      this.emitFile({ type: "asset", fileName: "calibration.html", source: render() });
    },
  };
}

export default defineConfig({
  plugins: [react(), calibrationStudio()],
});

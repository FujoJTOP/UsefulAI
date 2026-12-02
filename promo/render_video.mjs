// Deterministic 1920x1080@60fps Cinema Video & Keyframe Renderer for Useful AI Preview
// Uses native Node.js HTTP server + Edge Headless + lossless PNG pipe -> ffmpeg H.264 High Profile + AAC stereo.
// Usage:
//   node d:\math\promo\render_video.mjs --keyframes
//   node d:\math\promo\render_video.mjs --render [--fps 60]

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";

const ROOT = path.resolve("d:/math");
const SCRATCH = path.resolve(
  "C:/Users/hooya/.gemini/antigravity/brain/3dd30fdf-d1fc-4e1e-923c-0540a7310b38/scratch/promo_kf"
);
const OUT_MP4 = path.resolve("d:/math/assets/useful_ai_preview.mp4");
const SOUNDTRACK = path.resolve("d:/math/promo/soundtrack.wav");

const args = process.argv.slice(2);
const KEYFRAMES_ONLY = args.includes("--keyframes");
const fpsArgIdx = args.indexOf("--fps");
const FPS = fpsArgIdx >= 0 ? Number(args[fpsArgIdx + 1]) : 60;
const DURATION = 45.0;
const TOTAL_FRAMES = Math.round(DURATION * FPS);

const KEYFRAME_TIMES = [
  { name: "01_ux_opening", t: 3.4 },
  { name: "02_ux_studio_welcome", t: 9.2 },
  { name: "03_ux_live_thinking", t: 14.9 },
  { name: "04_ux_live_answer", t: 17.8 },
  { name: "05_ux_code_sandbox", t: 24.4 },
  { name: "06_ux_multilingual", t: 28.6 },
  { name: "07_ux_day_night_wipe", t: 31.6 },
  { name: "08_ux_manifesto", t: 36.8 },
  { name: "09_ux_finale", t: 42.3 },
];

function findEdge() {
  const candidates = [
    "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
    "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
    "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error("Microsoft Edge / Chrome not found");
}

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".wav": "audio/wav",
  ".css": "text/css",
};

// Driver snippet injected only during automated headless capture
function buildDriverScript() {
  const cfg = KEYFRAMES_ONLY
    ? { mode: "keyframes", list: KEYFRAME_TIMES }
    : { mode: "video", fps: FPS, totalFrames: TOTAL_FRAMES };
  return `
<script>
(async () => {
  const cfg = ${JSON.stringify(cfg)};
  try {
    await window.usefulPromoReady;
    // Extra settle frame so web fonts rasterize identically
    await new Promise(r => setTimeout(r, 250));
    const canvas = document.getElementById("cinema");
    const sendFrame = (query) => new Promise((resolve, reject) => {
      canvas.toBlob(async (blob) => {
        try {
          const res = await fetch("/upload?" + query, { method: "POST", body: blob });
          if (!res.ok) throw new Error("HTTP " + res.status);
          resolve();
        } catch (e) { reject(e); }
      }, "image/png");
    });

    if (cfg.mode === "keyframes") {
      for (let i = 0; i < cfg.list.length; i++) {
        const item = cfg.list[i];
        window.renderAt(item.t);
        await sendFrame("name=" + encodeURIComponent(item.name));
      }
    } else {
      for (let i = 0; i < cfg.totalFrames; i++) {
        window.renderAt(i / cfg.fps);
        await sendFrame("idx=" + i);
      }
    }
    await fetch("/done", { method: "POST" });
  } catch (err) {
    await fetch("/error", { method: "POST", body: String(err && err.stack || err) });
  }
})();
</script>`;
}

if (KEYFRAMES_ONLY) {
  fs.mkdirSync(SCRATCH, { recursive: true });
} else {
  fs.mkdirSync(path.dirname(OUT_MP4), { recursive: true });
}

let ff = null;
let ffDone = Promise.resolve();
if (!KEYFRAMES_ONLY) {
  ff = spawn(
    "ffmpeg",
    [
      "-y",
      "-hide_banner",
      "-loglevel",
      "warning",
      "-f",
      "image2pipe",
      "-vcodec",
      "png",
      "-framerate",
      String(FPS),
      "-i",
      "-",
      "-i",
      SOUNDTRACK,
      "-c:v",
      "libx264",
      "-preset",
      "medium",
      "-crf",
      "15",
      "-pix_fmt",
      "yuv420p",
      "-color_primaries",
      "bt709",
      "-color_trc",
      "bt709",
      "-colorspace",
      "bt709",
      "-c:a",
      "aac",
      "-b:a",
      "256k",
      "-ar",
      "48000",
      "-shortest",
      "-movflags",
      "+faststart",
      OUT_MP4,
    ],
    { stdio: ["pipe", "inherit", "inherit"] }
  );
  ffDone = new Promise((resolve, reject) => {
    ff.on("close", (code) =>
      code === 0 ? resolve() : reject(new Error(`ffmpeg exited with code ${code}`))
    );
    ff.on("error", reject);
  });
}

let received = 0;
const tStart = Date.now();
let edgeProc = null;

function writeToFfmpeg(buf) {
  return new Promise((resolve, reject) => {
    if (!ff || !ff.stdin.writable) return reject(new Error("ffmpeg stdin closed"));
    const ok = ff.stdin.write(buf);
    if (ok) resolve();
    else ff.stdin.once("drain", resolve);
  });
}

const server = http.createServer((req, res) => {
  const urlObj = new URL(req.url, "http://127.0.0.1");
  const pathname = decodeURIComponent(urlObj.pathname);

  if (req.method === "POST" && pathname === "/upload") {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", async () => {
      try {
        const buf = Buffer.concat(chunks);
        if (KEYFRAMES_ONLY) {
          const name = urlObj.searchParams.get("name") || `frame_${received}`;
          const outP = path.join(SCRATCH, `${name}.png`);
          fs.writeFileSync(outP, buf);
          received++;
          console.log(`[KF ${received}/${KEYFRAME_TIMES.length}] Saved ${name}.png (${(buf.length / 1024).toFixed(0)} KB)`);
        } else {
          await writeToFfmpeg(buf);
          received++;
          if (received % 180 === 0 || received === TOTAL_FRAMES) {
            const elapsed = (Date.now() - tStart) / 1000;
            const rate = received / Math.max(0.01, elapsed);
            const eta = (TOTAL_FRAMES - received) / Math.max(0.01, rate);
            console.log(
              `[Render] ${received}/${TOTAL_FRAMES} (${((received / TOTAL_FRAMES) * 100).toFixed(1)}%) | ${rate.toFixed(1)} fps | ETA ${eta.toFixed(1)}s`
            );
          }
        }
        res.writeHead(200);
        res.end("ok");
      } catch (e) {
        console.error("Upload error:", e);
        res.writeHead(500);
        res.end(String(e));
      }
    });
    return;
  }

  if (req.method === "POST" && pathname === "/done") {
    res.writeHead(200);
    res.end("bye");
    setTimeout(async () => {
      try {
        if (edgeProc) edgeProc.kill();
        if (ff) ff.stdin.end();
        await ffDone;
        const sec = ((Date.now() - tStart) / 1000).toFixed(1);
        if (KEYFRAMES_ONLY) {
          console.log(`Captured ${received} keyframes in ${sec}s -> ${SCRATCH}`);
        } else {
          const szMB = (fs.statSync(OUT_MP4).size / (1024 * 1024)).toFixed(2);
          console.log(`MASTER VIDEO COMPLETE in ${sec}s -> ${OUT_MP4} (${szMB} MB)`);
        }
        server.close(() => process.exit(0));
      } catch (e) {
        console.error("Finalize error:", e);
        process.exit(1);
      }
    }, 80);
    return;
  }

  if (req.method === "POST" && pathname === "/error") {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      console.error("Browser render error:", Buffer.concat(chunks).toString("utf8"));
      res.writeHead(200);
      res.end("ack");
      if (edgeProc) edgeProc.kill();
      if (ff) ff.kill();
      process.exit(1);
    });
    return;
  }

  // Static files from ROOT (inject driver script into /promo/index.html)
  const rel = pathname.replace(/^\/+/, "");
  const filePath = path.resolve(ROOT, rel);
  if (!filePath.startsWith(ROOT) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
    res.writeHead(404);
    res.end("Not found");
    return;
  }

  const ext = path.extname(filePath).toLowerCase();
  if (pathname === "/promo/index.html") {
    let html = fs.readFileSync(filePath, "utf8");
    html = html.replace("</body>", `${buildDriverScript()}\n</body>`);
    res.writeHead(200, { "Content-Type": MIME[".html"] });
    res.end(html);
    return;
  }

  res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream" });
  fs.createReadStream(filePath).pipe(res);
});

server.listen(0, "127.0.0.1", () => {
  const port = server.address().port;
  const url = `http://127.0.0.1:${port}/promo/index.html?render=1`;
  const edge = findEdge();
  console.log(`Launching headless browser -> ${url}`);
  edgeProc = spawn(
    edge,
    [
      "--headless=new",
      "--disable-gpu-sandbox",
      "--no-sandbox",
      "--window-size=1920,1080",
      "--force-device-scale-factor=1",
      "--autoplay-policy=no-user-gesture-required",
      "--mute-audio",
      url,
    ],
    { stdio: ["ignore", "ignore", "pipe"] }
  );
  edgeProc.stderr.on("data", (d) => {
    const s = d.toString();
    if (s.includes("CONSOLE") || s.includes("ERROR") || s.includes("FATAL")) {
      // suppress benign GPU/DevTools warnings unless fatal
    }
  });
});

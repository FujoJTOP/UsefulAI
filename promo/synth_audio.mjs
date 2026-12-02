// Useful AI Preview — 45s Intimate Felt Piano & Warm Chamber Strings Minimalist Score
// Inspired by Nils Frahm / Ólafur Arnalds / Anthropic Editorial Brand Films.
// 48 kHz, 16-bit PCM Stereo WAV, Key of F Major / D Minor (76 BPM calm contemplative rubato).

import fs from "node:fs";
import path from "node:path";

const SR = 48000;
const DURATION = 45.0;
const N = Math.floor(SR * DURATION);
const TWO_PI = Math.PI * 2;

const bufL = new Float32Array(N);
const bufR = new Float32Array(N);
const wetL = new Float32Array(N);
const wetR = new Float32Array(N);

let seed = 0x51a7b3c9;
function rand() {
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return (seed / 0xffffffff) * 2 - 1;
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(a, b, x) {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
}

function midiToHz(m) {
  return 440 * Math.pow(2, (m - 69) / 12);
}

// Intimate Felt-Hammer Upright Piano Voice (warm muted overtones, soft wooden key thump, realistic string inharmonicity)
function addFeltPiano(t0, midi, vel = 0.55, dur = 4.2, pan = 0.0) {
  const f0 = midiToHz(midi);
  const i0 = Math.max(0, Math.floor(t0 * SR));
  const i1 = Math.min(N, Math.floor((t0 + dur) * SR));
  // Subtle natural piano stereo spread (lower notes slightly left, higher slightly right)
  const autoPan = clamp(pan + (midi - 62) * 0.018, -0.65, 0.65);
  const gL = Math.cos(((autoPan + 1) * Math.PI) / 4);
  const gR = Math.sin(((autoPan + 1) * Math.PI) / 4);

  // Felt piano is wonderfully warm and damped: fundamental + soft 2nd + gentle 3rd + faint 4th
  // Higher harmonics decay faster (felt damping!)
  const B = 0.00018; // slight acoustic string inharmonicity
  const ph1 = rand() * 0.4;
  const ph2 = rand() * 0.4;
  const amp = vel * 0.28;

  // Soft felt hammer key thump (intimate close-mic upright felt character!)
  let thumpLp = 0;

  for (let i = i0; i < i1; i++) {
    const dt = i / SR - t0;
    const atk = dt < 0.014 ? smoothstep(0, 0.014, dt) : 1.0;
    const rel = dt > dur - 0.5 ? 1 - smoothstep(dur - 0.5, dur, dt) : 1.0;

    // Pitch-dependent natural string decay (low strings ring longer, high strings softer)
    const baseDecay = (1.75 + Math.max(0, (72 - midi) * 0.075)) * (0.85 + 0.3 * vel);
    const e1 = Math.exp(-dt / baseDecay);
    const e2 = Math.exp(-dt / (baseDecay * 0.52));
    const e3 = Math.exp(-dt / (baseDecay * 0.26));
    const e4 = Math.exp(-dt / (baseDecay * 0.13));

    const f1 = f0;
    const f2 = f0 * 2 * Math.sqrt(1 + B * 4);
    const f3 = f0 * 3 * Math.sqrt(1 + B * 9);
    const f4 = f0 * 4 * Math.sqrt(1 + B * 16);

    // Subtle unison string beating (2 strings per note detuned by ~0.5 cents)
    const str1 =
      (Math.sin(TWO_PI * f1 * dt + ph1) * 0.62 +
        Math.sin(TWO_PI * f1 * 1.00035 * dt + ph2) * 0.38) *
      e1 *
      0.72;
    const str2 = Math.sin(TWO_PI * f2 * dt) * e2 * (0.18 + 0.14 * vel);
    const str3 = Math.sin(TWO_PI * f3 * dt) * e3 * (0.055 + 0.07 * vel);
    const str4 = Math.sin(TWO_PI * f4 * dt) * e4 * (0.018 + 0.03 * vel);

    // Delicate wooden felt hammer impulse in first 22ms
    let hammer = 0;
    if (dt < 0.028) {
      thumpLp = thumpLp * 0.88 + rand() * 0.12;
      hammer = thumpLp * Math.exp(-dt * 150) * 0.16 * vel;
    }

    const val = (str1 + str2 + str3 + str4 + hammer) * atk * rel * amp;
    bufL[i] += val * gL;
    bufR[i] += val * gR;
    wetL[i] += val * gL * 0.52;
    wetR[i] += val * gR * 0.52;
  }
}

// Warm Bowed Chamber Cello / Muted Strings Ensemble (slow breathy legato swell, zero synth harshness)
function addChamberStrings(t0, t1, midiNotes, amp = 0.18, attack = 2.2, release = 2.8) {
  const i0 = Math.max(0, Math.floor(t0 * SR));
  const i1 = Math.min(N, Math.floor((t1 + release) * SR));

  for (let n = 0; n < midiNotes.length; n++) {
    const f0 = midiToHz(midiNotes[n]);
    const voices = [
      { det: -0.0024, pan: -0.45 + (n % 2) * 0.15, vibRate: 4.3, vibDepth: 0.0018 },
      { det: 0.0, pan: 0.05 * (n - 1), vibRate: 4.8, vibDepth: 0.0015 },
      { det: 0.0026, pan: 0.45 - (n % 2) * 0.15, vibRate: 5.1, vibDepth: 0.0019 },
    ];
    const perVoice = amp / (midiNotes.length * voices.length * 0.85);

    for (const v of voices) {
      const gL = Math.cos(((clamp(v.pan, -0.85, 0.85) + 1) * Math.PI) / 4);
      const gR = Math.sin(((clamp(v.pan, -0.85, 0.85) + 1) * Math.PI) / 4);
      let ph = rand() * TWO_PI;
      const vPh = rand() * TWO_PI;
      for (let i = i0; i < i1; i++) {
        const t = i / SR;
        let env = 1.0;
        if (t < t0 + attack) env = smoothstep(t0, t0 + attack, t);
        if (t > t1) env *= 1 - smoothstep(t1, t1 + release, t);
        if (env <= 0.0001) continue;

        const vib = 1 + Math.sin(TWO_PI * v.vibRate * t + vPh) * v.vibDepth * smoothstep(t0, t0 + 1.8, t);
        const f = f0 * (1 + v.det) * vib;
        ph += (TWO_PI * f) / SR;

        // Warm low-passed bowed string spectrum (rich cello body, gentle bow warmth)
        const s =
          Math.sin(ph) * 0.58 +
          Math.sin(ph * 2) * 0.26 +
          Math.sin(ph * 3) * 0.11 +
          Math.sin(ph * 4) * 0.04 +
          Math.sin(ph * 5) * 0.015;
        const val = s * env * perVoice;
        bufL[i] += val * gL;
        bufR[i] += val * gR;
        wetL[i] += val * gL * 0.72;
        wetR[i] += val * gR * 0.72;
      }
    }
  }
}

// Whisper-quiet tactile paper/page-turn breath accent (organic filtered air)
function addPaperBreath(t0, amp = 0.045, dur = 0.32, pan = 0.0) {
  const i0 = Math.max(0, Math.floor(t0 * SR));
  const i1 = Math.min(N, Math.floor((t0 + dur) * SR));
  const gL = Math.cos(((clamp(pan, -0.8, 0.8) + 1) * Math.PI) / 4);
  const gR = Math.sin(((clamp(pan, -0.8, 0.8) + 1) * Math.PI) / 4);
  let lp1 = 0, lp2 = 0;
  for (let i = i0; i < i1; i++) {
    const u = (i / SR - t0) / dur;
    const env = Math.sin(Math.PI * u) * Math.exp(-u * 1.4);
    const n = rand();
    lp1 = lp1 * 0.78 + n * 0.22;
    lp2 = lp2 * 0.94 + lp1 * 0.06;
    const band = (lp1 - lp2) * env * amp;
    bufL[i] += band * gL;
    bufR[i] += band * gR;
    wetL[i] += band * gL * 0.35;
    wetR[i] += band * gR * 0.35;
  }
}

// =========================================================================
// MINIMALIST EDITORIAL SCORE (45.0s · F Major / D Minor · Calm 76 BPM)
// =========================================================================
// Notes reference:
// F2=41, G2=43, A2=45, Bb2=46, C3=48, D3=50, E3=52, F3=53, G3=55, A3=57, Bb3=58, C4=60,
// D4=62, E4=64, F4=65, G4=67, A4=69, Bb4=70, C5=72, D5=74, E5=76, F5=77, G5=79, A5=81

// SCENE 1 (0.0 – 5.5s): "How we create the AI Model?" — Solitary Intimate Felt Piano
addFeltPiano(0.55, 53, 0.42, 4.8); // F3
addFeltPiano(1.35, 60, 0.38, 4.2); // C4
addFeltPiano(2.15, 69, 0.48, 4.5); // A4
addFeltPiano(3.05, 67, 0.40, 3.8); // G4
addFeltPiano(3.95, 65, 0.38, 4.2); // F4
addChamberStrings(1.2, 6.0, [41, 53, 60], 0.08, 2.5, 2.2); // Barely audible warm cello breath

// SCENE 2 (5.5 – 11.5s): The Legacy Wall -> Simpler Question (Dm9 contemplative)
addPaperBreath(5.45, 0.038, 0.35, -0.2);
addFeltPiano(5.75, 50, 0.48, 5.2); // D3
addFeltPiano(6.50, 57, 0.40, 4.4); // A3
addFeltPiano(7.25, 64, 0.46, 4.2); // E4
addFeltPiano(8.05, 65, 0.44, 4.0); // F4
addFeltPiano(8.85, 62, 0.40, 3.8); // D4
addFeltPiano(9.65, 60, 0.42, 4.0); // C4
addFeltPiano(10.45, 57, 0.44, 4.2); // A3
addChamberStrings(5.6, 11.4, [38, 50, 57, 64], 0.13, 2.0, 2.0); // Warm Dm9 strings

// SCENE 3 (11.5 – 18.0s): 01 · Delta-Tape (Steady gentle arpeggiated piano motion — BbMaj7 -> C6)
addPaperBreath(11.45, 0.042, 0.32, 0.25);
const s3Chords = [
  // BbMaj7 (11.6 - 14.8)
  { t: 11.65, n: 46, v: 0.54 }, { t: 12.15, n: 53, v: 0.40 }, { t: 12.65, n: 62, v: 0.48 },
  { t: 13.15, n: 65, v: 0.46 }, { t: 13.65, n: 69, v: 0.50 }, { t: 14.15, n: 65, v: 0.40 },
  // C6/9 (14.8 - 18.0)
  { t: 14.75, n: 48, v: 0.54 }, { t: 15.25, n: 55, v: 0.42 }, { t: 15.75, n: 64, v: 0.50 },
  { t: 16.25, n: 67, v: 0.48 }, { t: 16.75, n: 72, v: 0.52 }, { t: 17.30, n: 69, v: 0.42 },
];
for (const c of s3Chords) addFeltPiano(c.t, c.n, c.v, 4.4);
addChamberStrings(11.6, 14.8, [46, 53, 62, 69], 0.16, 1.4, 1.8);
addChamberStrings(14.7, 18.0, [48, 55, 64, 67], 0.17, 1.4, 1.8);

// SCENE 4 (18.0 – 25.0s): 02 · Sparse Memory 10.32B (<3 GB) — Dignified Rising Motif (Fmaj7 -> Dm9 -> BbMaj7)
addPaperBreath(17.95, 0.04, 0.34, -0.2);
const s4Notes = [
  { t: 18.15, n: 41, v: 0.58 }, { t: 18.18, n: 53, v: 0.46 }, { t: 18.65, n: 60, v: 0.44 },
  { t: 19.15, n: 69, v: 0.54 }, { t: 19.65, n: 72, v: 0.56 }, { t: 20.15, n: 76, v: 0.52 },
  { t: 20.70, n: 74, v: 0.48 }, { t: 21.25, n: 72, v: 0.46 },
  { t: 21.75, n: 50, v: 0.56 }, { t: 22.25, n: 57, v: 0.44 }, { t: 22.75, n: 65, v: 0.50 },
  { t: 23.25, n: 69, v: 0.54 }, { t: 23.80, n: 74, v: 0.56 }, { t: 24.35, n: 72, v: 0.48 },
];
for (const c of s4Notes) addFeltPiano(c.t, c.n, c.v, 4.5);
addChamberStrings(18.1, 21.7, [41, 53, 60, 69, 76], 0.21, 1.5, 2.0);
addChamberStrings(21.6, 25.1, [38, 50, 57, 65, 72], 0.22, 1.5, 2.0);

// SCENE 5 (25.0 – 32.0s): 03 · Wavefront (4 Quiet Passes) & Compiler Verification
addPaperBreath(24.95, 0.04, 0.30, 0.2);
// 4 subtle felt-piano chords synced to the 4 holographic crystallization passes (25.5, 26.3, 27.1, 27.9)
addFeltPiano(25.50, 46, 0.54, 4.2); addFeltPiano(25.52, 62, 0.46, 3.8);
addFeltPiano(26.30, 65, 0.50, 3.8); addFeltPiano(26.32, 69, 0.46, 3.8);
addFeltPiano(27.10, 48, 0.54, 4.2); addFeltPiano(27.12, 67, 0.52, 3.8);
addFeltPiano(27.90, 72, 0.58, 4.6); addFeltPiano(27.93, 76, 0.50, 4.6);

// Verification gentle ascending pulse (28.7 -> 32.0)
addFeltPiano(28.75, 45, 0.52, 4.5); // A2
addFeltPiano(29.35, 60, 0.46, 3.8); // C4
addFeltPiano(29.95, 64, 0.50, 4.0); // E4
addFeltPiano(30.55, 69, 0.54, 4.2); // A4
addFeltPiano(31.20, 72, 0.52, 4.4); // C5
addChamberStrings(25.2, 28.6, [46, 53, 62, 69, 72], 0.23, 1.3, 1.8);
addChamberStrings(28.5, 32.1, [45, 52, 60, 69, 76], 0.23, 1.3, 2.0);

// SCENE 6 (32.0 – 37.5s): Editorial Philosophy Moment — Warm Emotional Crest
addPaperBreath(31.95, 0.038, 0.35, 0.0);
addChamberStrings(32.0, 37.6, [46, 53, 58, 65, 72, 74], 0.27, 1.6, 2.6); // Rich BbMaj9 -> C swell
addFeltPiano(32.25, 46, 0.56, 5.0);
addFeltPiano(32.90, 62, 0.52, 4.6);
addFeltPiano(33.65, 69, 0.56, 4.6);
addFeltPiano(34.45, 74, 0.60, 4.8);
addFeltPiano(35.30, 48, 0.58, 5.2); // C3 dominant gentle lift
addFeltPiano(35.95, 67, 0.54, 4.8);
addFeltPiano(36.65, 72, 0.58, 5.0);

// SCENE 7 (37.5 – 45.0s): "Useful AI Preview / coming soon" — Timeless Resolved Fadd9 Cadence
addFeltPiano(37.70, 41, 0.62, 7.2); // Deep warm F2
addFeltPiano(37.73, 53, 0.52, 7.0); // F3
addFeltPiano(37.76, 60, 0.48, 6.8); // C4
addFeltPiano(37.80, 69, 0.56, 6.8); // A4
addFeltPiano(38.95, 72, 0.50, 5.8); // C5 on "Useful AI Preview"
addFeltPiano(40.25, 67, 0.44, 4.6); // G4 (add9 warmth) on "coming soon"
addFeltPiano(41.40, 65, 0.40, 3.6); // F4 serene resolution
addChamberStrings(37.6, 42.6, [41, 53, 60, 67, 69], 0.24, 1.0, 3.2);

// =========================================================================
// NATURAL CONCERT-ROOM STEREO REVERB (Warm Wood Hall — Smooth & Intimate)
// =========================================================================
function applyRoomReverb(inArr, outArr, combDelays, apDelays) {
  const combs = combDelays.map((d) => ({ buf: new Float32Array(d), idx: 0, lp: 0, fb: 0.81, damp: 0.46 }));
  const aps = apDelays.map((d) => ({ buf: new Float32Array(d), idx: 0, g: 0.48 }));
  for (let i = 0; i < N; i++) {
    const x = inArr[i];
    let sum = 0;
    for (let c = 0; c < combs.length; c++) {
      const cb = combs[c];
      const y = cb.buf[cb.idx];
      cb.lp = y * (1 - cb.damp) + cb.lp * cb.damp;
      cb.buf[cb.idx] = x + cb.lp * cb.fb;
      cb.idx = (cb.idx + 1) % cb.buf.length;
      sum += y;
    }
    let y = sum * 0.26;
    for (let a = 0; a < aps.length; a++) {
      const ap = aps[a];
      const bufOut = ap.buf[ap.idx];
      const v = y + bufOut * ap.g;
      ap.buf[ap.idx] = v;
      ap.idx = (ap.idx + 1) % ap.buf.length;
      y = bufOut - v * ap.g;
    }
    outArr[i] = y;
  }
}

const revL = new Float32Array(N);
const revR = new Float32Array(N);
applyRoomReverb(wetL, revL, [1553, 1811, 2089, 2377], [499, 193]);
applyRoomReverb(wetR, revR, [1597, 1847, 2129, 2417], [523, 211]);

// Gentle analog tape warmth & mastering (-1.5 dBFS headroom)
const mixL = new Float32Array(N);
const mixR = new Float32Array(N);
let peak = 1e-6;
for (let i = 0; i < N; i++) {
  const t = i / SR;
  const fade = smoothstep(0.0, 0.35, t) * (1 - smoothstep(43.2, 44.92, t));
  const l = (bufL[i] + revL[i] * 0.56 + revR[i] * 0.16) * fade;
  const r = (bufR[i] + revR[i] * 0.56 + revL[i] * 0.16) * fade;
  const sl = Math.tanh(l * 1.08);
  const sr = Math.tanh(r * 1.08);
  mixL[i] = sl;
  mixR[i] = sr;
  if (Math.abs(sl) > peak) peak = Math.abs(sl);
  if (Math.abs(sr) > peak) peak = Math.abs(sr);
}

const norm = 0.84 / peak;
const pcm = Buffer.alloc(N * 4);
for (let i = 0; i < N; i++) {
  const sL = Math.max(-32767, Math.min(32767, Math.round(mixL[i] * norm * 32767)));
  const sR = Math.max(-32767, Math.min(32767, Math.round(mixR[i] * norm * 32767)));
  pcm.writeInt16LE(sL, i * 4);
  pcm.writeInt16LE(sR, i * 4 + 2);
}

const outPath = path.resolve("d:/math/promo/soundtrack.wav");
fs.mkdirSync(path.dirname(outPath), { recursive: true });
const header = Buffer.alloc(44);
header.write("RIFF", 0);
header.writeUInt32LE(36 + pcm.length, 4);
header.write("WAVE", 8);
header.write("fmt ", 12);
header.writeUInt32LE(16, 16);
header.writeUInt16LE(1, 20);
header.writeUInt16LE(2, 22);
header.writeUInt32LE(SR, 24);
header.writeUInt32LE(SR * 4, 28);
header.writeUInt16LE(4, 32);
header.writeUInt16LE(16, 34);
header.write("data", 36);
header.writeUInt32LE(pcm.length, 40);

fs.writeFileSync(outPath, Buffer.concat([header, pcm]));
console.log(`Synthesized intimate felt-piano score -> ${outPath} | ${DURATION}s | peak_before_norm=${peak.toFixed(3)}`);

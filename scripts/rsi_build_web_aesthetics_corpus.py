#!/usr/bin/env python3
"""
Build Disjoint Modern Web Design & Visual Aesthetics Training Corpus (`data/rsi_web_aesthetics_train.jsonl`).
=============================================================================================================
All 12 training systems + 2 held-out web-CE validation systems cover completely distinct domains
(botanical roastery, orbital control, ceramics gallery, quantum hardware, alpine observatory,
Swiss typography, marine acoustics, audio synthesizer, rail transit, horology atelier, renewable
microgrid, modernist film archive, plus 2 held-out validation domains: greenhouse telemetry &
nordic bookstore) — STRICTLY DISJOINT from the 3 live aesthetic test briefs
(`AI Research Lab`, `Physics Harmonic Oscillator Dashboard`, `Editorial Architecture Portfolio`)!
"""
import json
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(ROOT_DIR, "data", "rsi_web_aesthetics_train.jsonl")


def make_dark_telemetry_page(brand, subtitle, bg, panel, accent, accent2, metrics, slider1, slider2, formula_js):
    cards_html = "\n      ".join(
        f'<article class="card"><span class="label">{k}</span><strong class="val">{v}</strong><small class="delta">{d}</small></article>'
        for k, v, d in metrics
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{brand} — {subtitle}</title>
  <style>
    :root {{
      --bg: {bg};
      --panel: {panel};
      --text: #e8eef5;
      --muted: #8ea0b5;
      --accent: {accent};
      --accent2: {accent2};
      --border: rgba(255, 255, 255, 0.10);
      --radius: 16px;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
      background: radial-gradient(circle at 15% 15%, rgba(56, 189, 248, 0.12), transparent 45%), var(--bg);
      color: var(--text);
      line-height: 1.6;
      min-height: 100vh;
    }}
    header {{
      max-width: 1120px;
      margin: 0 auto;
      padding: 24px 28px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid var(--border);
    }}
    .brand {{ font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--accent); }}
    nav {{ display: flex; gap: 22px; }}
    nav a {{ color: var(--muted); text-decoration: none; font-size: 0.92rem; transition: color 0.2s ease; }}
    nav a:hover {{ color: var(--text); }}
    main {{ max-width: 1120px; margin: 0 auto; padding: 40px 28px 64px; display: grid; gap: 32px; }}
    .hero {{ display: grid; grid-template-columns: 1.3fr 1fr; gap: 28px; align-items: center; }}
    h1 {{ font-size: clamp(2rem, 4vw, 3.2rem); line-height: 1.12; letter-spacing: -0.02em; margin-bottom: 14px; }}
    .sub {{ color: var(--muted); max-width: 54ch; }}
    .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 18px; }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 22px;
      backdrop-filter: blur(12px);
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.28);
      transition: transform 0.22s ease, border-color 0.22s ease;
    }}
    .card:hover {{ transform: translateY(-4px); border-color: var(--accent); }}
    .label {{ display: block; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.09em; color: var(--muted); }}
    .val {{ display: block; font-size: 1.85rem; margin: 8px 0 4px; color: var(--accent); }}
    .delta {{ color: var(--accent2); font-size: 0.85rem; }}
    .sim-box {{ display: grid; grid-template-columns: 2fr 1fr; gap: 22px; align-items: stretch; }}
    canvas {{ width: 100%; height: 260px; background: rgba(0, 0, 0, 0.35); border-radius: 12px; border: 1px solid var(--border); display: block; }}
    .controls {{ display: flex; flex-direction: column; gap: 16px; justify-content: center; }}
    .ctrl label {{ display: flex; justify-content: space-between; font-size: 0.88rem; color: var(--muted); margin-bottom: 6px; }}
    input[type="range"] {{ width: 100%; accent-color: var(--accent); }}
    footer {{ max-width: 1120px; margin: 0 auto; padding: 24px 28px; color: var(--muted); border-top: 1px solid var(--border); font-size: 0.85rem; }}
    @media (max-width: 820px) {{ .hero, .sim-box {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <header>
    <div class="brand">{brand}</div>
    <nav><a href="#telemetry">Telemetry</a><a href="#simulation">Simulation</a><a href="#system">System</a></nav>
  </header>
  <main>
    <section class="hero">
      <div>
        <h1>{subtitle}</h1>
        <p class="sub">Real-time analytical telemetry and interactive waveform dynamics rendered with zero external dependencies.</p>
      </div>
      <div class="card">
        <svg viewBox="0 0 280 120" width="100%" height="120" aria-label="System schematic">
          <defs><linearGradient id="g1" x1="0%" y1="0%" x2="100%" y2="0%"><stop offset="0%" stop-color="{accent}"/><stop offset="100%" stop-color="{accent2}"/></linearGradient></defs>
          <path d="M16 90 Q 75 18, 140 60 T 264 30" fill="none" stroke="url(#g1)" stroke-width="3.5" stroke-linecap="round"/>
          <circle cx="16" cy="90" r="5" fill="{accent}"/><circle cx="140" cy="60" r="5" fill="{accent2}"/><circle cx="264" cy="30" r="5" fill="{accent}"/>
        </svg>
      </div>
    </section>
    <section id="telemetry" class="metrics">
      {cards_html}
    </section>
    <section id="simulation" class="card sim-box">
      <canvas id="simCanvas" width="640" height="260"></canvas>
      <div class="controls">
        <div class="ctrl"><label><span>{slider1}</span><span id="v1">2.4</span></label><input id="s1" type="range" min="0.5" max="6.0" step="0.1" value="2.4"></div>
        <div class="ctrl"><label><span>{slider2}</span><span id="v2">0.25</span></label><input id="s2" type="range" min="0.02" max="1.2" step="0.02" value="0.25"></div>
      </div>
    </section>
  </main>
  <footer>{brand} · Precision Engineering Interface</footer>
  <script>
    const cv = document.getElementById('simCanvas');
    const ctx = cv.getContext('2d');
    const s1 = document.getElementById('s1'), s2 = document.getElementById('s2');
    const v1 = document.getElementById('v1'), v2 = document.getElementById('v2');
    let phase = 0;
    function draw() {{
      const p1 = parseFloat(s1.value), p2 = parseFloat(s2.value);
      v1.textContent = p1.toFixed(1); v2.textContent = p2.toFixed(2);
      ctx.clearRect(0, 0, cv.width, cv.height);
      ctx.strokeStyle = 'rgba(255,255,255,0.08)';
      ctx.beginPath(); ctx.moveTo(0, cv.height / 2); ctx.lineTo(cv.width, cv.height / 2); ctx.stroke();
      ctx.strokeStyle = '{accent}'; ctx.lineWidth = 2.5; ctx.beginPath();
      for (let x = 0; x < cv.width; x++) {{
        const t = x / 60.0;
        const y = cv.height / 2 - ({formula_js}) * 92;
        if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }}
      ctx.stroke();
      phase += 0.04;
      requestAnimationFrame(draw);
    }}
    s1.addEventListener('input', () => {{ v1.textContent = s1.value; }});
    s2.addEventListener('input', () => {{ v2.textContent = s2.value; }});
    draw();
  </script>
</body>
</html>"""


def make_editorial_gallery_page(brand, subtitle, bg, surface, ink, muted, accent, items):
    cats = sorted(set(c for _, c, _ in items))
    tabs = '<button class="tab active" data-cat="all">All</button>' + "".join(
        f'<button class="tab" data-cat="{c.lower()}">{c}</button>' for c in cats
    )
    cards = []
    for idx, (title, cat, desc) in enumerate(items):
        span = ' style="grid-column: span 2;"' if idx == 0 else ""
        cards.append(
            f'<article class="work" data-cat="{cat.lower()}"{span}>'
            f'<svg viewBox="0 0 240 130" width="100%" height="130"><rect x="12" y="12" width="216" height="106" fill="none" stroke="{accent}" stroke-width="1.5"/>'
            f'<line x1="12" y1="65" x2="228" y2="65" stroke="{muted}" stroke-dasharray="4 4"/><circle cx="{70 + idx * 28}" cy="65" r="24" fill="none" stroke="{ink}" stroke-width="1.6"/></svg>'
            f'<span class="tag">{cat}</span><h3>{title}</h3><p>{desc}</p></article>'
        )
    cards_html = "\n      ".join(cards)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{brand} — {subtitle}</title>
  <style>
    :root {{
      --bg: {bg};
      --surface: {surface};
      --ink: {ink};
      --muted: {muted};
      --accent: {accent};
      --line: rgba(24, 24, 24, 0.14);
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: Georgia, 'Times New Roman', serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.65;
    }}
    header {{
      max-width: 1080px;
      margin: 0 auto;
      padding: 28px 24px;
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      border-bottom: 1px solid var(--line);
    }}
    .logo {{ font-size: 1.15rem; letter-spacing: 0.14em; text-transform: uppercase; }}
    nav {{ display: flex; gap: 24px; font-family: system-ui, sans-serif; font-size: 0.85rem; }}
    nav a {{ color: var(--muted); text-decoration: none; }}
    nav a:hover {{ color: var(--ink); }}
    main {{ max-width: 1080px; margin: 0 auto; padding: 48px 24px 72px; }}
    .intro {{ max-width: 660px; margin-bottom: 36px; }}
    h1 {{ font-size: clamp(2.1rem, 4.5vw, 3.5rem); font-weight: 400; line-height: 1.14; margin-bottom: 14px; }}
    .intro p {{ color: var(--muted); font-family: system-ui, sans-serif; }}
    .tabs {{ display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 28px; }}
    .tab {{
      font-family: system-ui, sans-serif;
      border: 1px solid var(--line);
      background: transparent;
      color: var(--ink);
      padding: 8px 18px;
      border-radius: 999px;
      cursor: pointer;
      transition: background 0.2s ease, color 0.2s ease;
    }}
    .tab.active, .tab:hover {{ background: var(--ink); color: var(--bg); border-color: var(--ink); }}
    .gallery {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 22px; }}
    .work {{
      background: var(--surface);
      border: 1px solid var(--line);
      padding: 22px;
      border-radius: 10px;
      transition: transform 0.25s ease, box-shadow 0.25s ease;
    }}
    .work:hover {{ transform: translateY(-4px); box-shadow: 0 14px 28px rgba(0, 0, 0, 0.08); }}
    .work.hidden {{ display: none; }}
    .tag {{ display: inline-block; margin-top: 14px; font-family: system-ui, sans-serif; font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase; color: var(--accent); }}
    h3 {{ font-size: 1.25rem; font-weight: 500; margin: 6px 0 8px; }}
    .work p {{ font-family: system-ui, sans-serif; font-size: 0.9rem; color: var(--muted); }}
    footer {{ max-width: 1080px; margin: 0 auto; padding: 24px; border-top: 1px solid var(--line); font-family: system-ui, sans-serif; font-size: 0.84rem; color: var(--muted); }}
    @media (max-width: 820px) {{ .gallery {{ grid-template-columns: 1fr; }} .work {{ grid-column: span 1 !important; }} }}
  </style>
</head>
<body>
  <header>
    <div class="logo">{brand}</div>
    <nav><a href="#works">Works</a><a href="#studio">Studio</a><a href="#contact">Contact</a></nav>
  </header>
  <main>
    <section class="intro">
      <h1>{subtitle}</h1>
      <p>Curated material studies balancing quiet proportion, natural tone, and geometric structure.</p>
    </section>
    <div class="tabs">{tabs}</div>
    <section id="works" class="gallery">
      {cards_html}
    </section>
  </main>
  <footer>{brand} · Editorial Archive</footer>
  <script>
    const tabs = document.querySelectorAll('.tab');
    const works = document.querySelectorAll('.work');
    tabs.forEach(btn => btn.addEventListener('click', () => {{
      tabs.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const cat = btn.dataset.cat;
      works.forEach(w => {{
        w.classList.toggle('hidden', cat !== 'all' && w.dataset.cat !== cat);
      }});
    }}));
  </script>
</body>
</html>"""


def main():
    records = [
        # --- 12 DISJOINT TRAINING SYSTEMS ---
        {
            "split": "train", "id": "orbital_telemetry",
            "prompt": "Build a complete standalone HTML5/CSS3/JS orbital aerospace telemetry console with dark slate glassmorphism, amber accents, live canvas trajectory wave, and interactive sliders. Output pure HTML starting with <!DOCTYPE html>.",
            "html": make_dark_telemetry_page(
                "ASTRION ORBITAL", "Low-Earth Telemetry & Trajectory Console", "#090d16", "rgba(18, 25, 40, 0.78)",
                "#f59e0b", "#38bdf8",
                [("Apogee", "418 km", "+0.4 km nominal"), ("Velocity", "7.66 km/s", "Locked"), ("Thermal", "294 K", "Balanced"), ("Downlink", "1.4 Gbps", "Ka-Band")],
                "Orbital Harmonic", "Drag Decay", "Math.exp(-p2 * t * 0.25) * Math.sin(p1 * t + phase)"
            ),
        },
        {
            "split": "train", "id": "quantum_hardware",
            "prompt": "Design a complete standalone HTML5/CSS3/JS dark obsidian landing page for a cryogenic quantum hardware lab with cyan/emerald CSS tokens, metric cards, inline SVG schematic, and live pulse canvas. Output pure HTML starting with <!DOCTYPE html>.",
            "html": make_dark_telemetry_page(
                "CRYOQ LABS", "Superconducting Qubit Architecture & Control", "#070b12", "rgba(15, 23, 38, 0.82)",
                "#22d3ee", "#10b981",
                [("Coherence T2", "420 us", "+18% rev-4"), ("2Q Gate Fidelity", "99.72%", "Verified"), ("Stage Temp", "11 mK", "Dilution OK"), ("Qubits", "128", "Heavy-Hex")],
                "Drive Frequency", "Decoherence Rate", "Math.exp(-p2 * t * 0.35) * Math.cos(p1 * t - phase)"
            ),
        },
        {
            "split": "train", "id": "marine_acoustics",
            "prompt": "Create a complete standalone HTML5/CSS3/JS deep-sea marine acoustics studio interface with midnight teal aesthetic, bioluminescent mint tokens, live sonar canvas, and interactive frequency sliders. Output pure HTML starting with <!DOCTYPE html>.",
            "html": make_dark_telemetry_page(
                "PELAGIC STUDIO", "Abyssal Hydrophone & Sonar Signal Monitor", "#051218", "rgba(10, 30, 38, 0.82)",
                "#2dd4bf", "#60a5fa",
                [("Depth", "3,840 m", "Abyssal"), ("Salinity", "34.7 PSU", "Stable"), ("SNR", "28.4 dB", "Clean Array"), ("Sample Rate", "96 kHz", "24-bit")],
                "Sonar Carrier", "Attenuation", "Math.exp(-p2 * t * 0.2) * Math.sin(p1 * t + phase) * Math.cos(0.4 * t)"
            ),
        },
        {
            "split": "train", "id": "microgrid_console",
            "prompt": "Build a complete standalone HTML5/CSS3/JS renewable microgrid energy dashboard with slate charcoal cards, solar emerald tokens, live grid load canvas, and interactive sliders. Output pure HTML starting with <!DOCTYPE html>.",
            "html": make_dark_telemetry_page(
                "HELIOS GRID", "Distributed Microgrid Frequency & Storage", "#0b1117", "rgba(20, 29, 38, 0.85)",
                "#34d399", "#fbbf24",
                [("Solar Yield", "14.8 MW", "+9.2% peak"), ("Battery SOC", "86%", "4.2 MWh"), ("Grid Freq", "60.00 Hz", "Sync"), ("Carbon Offset", "94%", "Zero-Coal")],
                "Inverter Phase", "Load Damping", "Math.exp(-p2 * t * 0.15) * Math.sin(p1 * t + phase)"
            ),
        },
        {
            "split": "train", "id": "alpine_weather",
            "prompt": "Design a complete standalone HTML5/CSS3/JS alpine meteorology observatory dashboard with arctic navy surfaces, glacier blue tokens, live atmospheric wave canvas, and responsive grid. Output pure HTML starting with <!DOCTYPE html>.",
            "html": make_dark_telemetry_page(
                "NORDPEAK METEO", "High-Altitude Wind & Pressure Observatory", "#0a1324", "rgba(18, 32, 56, 0.80)",
                "#38bdf8", "#a78bfa",
                [("Elevation", "3,454 m", "Ridge Station"), ("Wind Gust", "68 km/h", "NW Vector"), ("Barometer", "672 hPa", "Falling"), ("Snowpack", "214 cm", "Consolidated")],
                "Gust Period", "Turbulence", "Math.exp(-p2 * t * 0.18) * Math.sin(p1 * t + phase)"
            ),
        },
        {
            "split": "train", "id": "synth_audio_lab",
            "prompt": "Create a complete standalone HTML5/CSS3/JS analog synthesizer audio lab page with carbon black styling, electric coral accents, live oscilloscope canvas, and frequency/resonance sliders. Output pure HTML starting with <!DOCTYPE html>.",
            "html": make_dark_telemetry_page(
                "KINETIC SYNTH", "Polyphonic Modular Oscillator Workbench", "#0d0d10", "rgba(26, 26, 32, 0.86)",
                "#fb7185", "#f59e0b",
                [("Voices", "8 Poly", "Zero-Latency"), ("Filter Cutoff", "2.8 kHz", "24 dB/oct"), ("Headroom", "-1.2 dB", "Clean"), ("Clock", "124 BPM", "MIDI Sync")],
                "Oscillator Pitch", "Envelope Decay", "Math.exp(-p2 * t * 0.30) * Math.sin(p1 * t + phase)"
            ),
        },
        {
            "split": "train", "id": "botanical_roastery",
            "prompt": "Create a complete standalone HTML5/CSS3/JS minimalist editorial webpage for a Nordic botanical coffee roastery with warm ivory tones, CSS Grid gallery, inline SVG geometry, and interactive filter tabs. Output pure HTML starting with <!DOCTYPE html>.",
            "html": make_editorial_gallery_page(
                "SOLVANG ROASTERS", "Single-Origin Nordic Coffee & Botanical Archive",
                "#f7f4ee", "#ffffff", "#1f2421", "#656d67", "#3d6b52",
                [
                    ("Nyeri Washed AA", "Filter", "Bright red currant and bergamot clarity roasted light for pour-over."),
                    ("Huila Pink Bourbon", "Filter", "Silky stone fruit sweetness balanced with jasmine aromatics."),
                    ("Antigua Reserve", "Espresso", "Velvety dark cacao and toasted hazelnut body for modern espresso."),
                    ("Sidama Natural", "Seasonal", "Sun-dried heirloom berries with clean honey finish."),
                ]
            ),
        },
        {
            "split": "train", "id": "ceramics_gallery",
            "prompt": "Design a complete standalone HTML5/CSS3/JS contemporary ceramics and sculpture portfolio with stone linen background, terracotta accents, asymmetric CSS Grid gallery, SVG line art, and filter buttons. Output pure HTML starting with <!DOCTYPE html>.",
            "html": make_editorial_gallery_page(
                "KILN ATELIER", "Wheel-Thrown Stoneware & Spatial Objects",
                "#f4f1ea", "#fcfbf8", "#231f1d", "#726a64", "#b85d3b",
                [
                    ("Ash-Glazed Vessel IV", "Vessel", "Wood-fired stoneware capturing organic kiln texture and subtle warmth."),
                    ("Basalt Tea Bowl", "Tableware", "Hand-trimmed black clay finished in matte iron glaze."),
                    ("Fluted Plinth Study", "Sculpture", "Architectural fluted column exploring light shadow geometry."),
                    ("Raw Linen Carafe", "Tableware", "Minimal unglazed exterior paired with clear interior silica seal."),
                ]
            ),
        },
        {
            "split": "train", "id": "horology_atelier",
            "prompt": "Build a complete standalone HTML5/CSS3/JS luxury mechanical watchmaking editorial archive with ivory parchment palette, espresso bronze accents, geometric SVG schematics, and interactive collection filter tabs. Output pure HTML starting with <!DOCTYPE html>.",
            "html": make_editorial_gallery_page(
                "CALIBER VERNE", "Independent Mechanical Horology & Chronometry",
                "#f8f5ef", "#ffffff", "#1e1a17", "#6f675f", "#9c6b3b",
                [
                    ("Caliber 01 Chronometer", "Dress", "Free-sprung balance wheel with 72-hour twin-barrel power reserve."),
                    ("Regulator Moonphase", "Complication", "Off-center enamel sub-dials framed by hand-beveled bridges."),
                    ("Field Titanium 38", "Instrument", "Brushed grade-5 titanium case with high-contrast sector dial."),
                    ("Split-Seconds Monopusher", "Complication", "Column-wheel chronograph calibrated to one-fifth second precision."),
                ]
            ),
        },
        {
            "split": "train", "id": "swiss_typography",
            "prompt": "Create a complete standalone HTML5/CSS3/JS Swiss modernist typography showcase with crisp paper white surface, crimson accent, CSS custom properties, responsive grid specimens, and category filter tabs. Output pure HTML starting with <!DOCTYPE html>.",
            "html": make_editorial_gallery_page(
                "BASEL FOUNDRY", "Swiss Grid Systems & Editorial Type Specimens",
                "#fafaf8", "#ffffff", "#141414", "#5c5c5c", "#c81e1e",
                [
                    ("Helvetica Neue Grid", "Sans", "Strict modular rhythm built for high-density signage and interfaces."),
                    ("Garamond Optical Text", "Serif", "Balanced humanist proportions engineered for long-form print comfort."),
                    ("Mono Code 14", "Mono", "Tabular numerals and unambiguous glyphs for technical publishing."),
                    ("Poster Condensed Display", "Display", "Tight tracking headlines calibrated for architectural exhibitions."),
                ]
            ),
        },
        {
            "split": "train", "id": "film_archive",
            "prompt": "Design a complete standalone HTML5/CSS3/JS modernist film and photography archive webpage with warm sand background, charcoal ink, asymmetric CSS Grid cards, hover lift transitions, and genre filter buttons. Output pure HTML starting with <!DOCTYPE html>.",
            "html": make_editorial_gallery_page(
                "LUMINA ARCHIVE", "Analog Cinema & Medium-Format Photography",
                "#f3efe8", "#fbf9f5", "#1c1c1e", "#696660", "#4b5563",
                [
                    ("Northern Light 1974", "Documentary", "Restored 35mm monochrome study of coastal timber structures."),
                    ("Concrete Silence", "Photography", "Large-format silver gelatin plates of modernist civic halls."),
                    ("Nocturne in Kyoto", "Cinema", "Hand-processed color negative essay on rain and neon reflections."),
                    ("Desert Horizon", "Photography", "Minimalist panoramic compositions from arid salt flats."),
                ]
            ),
        },
        {
            "split": "train", "id": "rail_transit",
            "prompt": "Create a complete standalone HTML5/CSS3/JS urban rail transit showcase with dark obsidian header, emerald and gold accents, responsive route metrics grid, inline SVG diagram, and interactive dispatch canvas. Output pure HTML starting with <!DOCTYPE html>.",
            "html": make_dark_telemetry_page(
                "METRO VECTOR", "Autonomous High-Speed Rail Dispatch Network", "#0a0f14", "rgba(17, 25, 34, 0.85)",
                "#10b981", "#eab308",
                [("On-Time Rate", "99.4%", "+0.6% YoY"), ("Active Trains", "142", "Peak Headway"), ("Headway", "95 sec", "CBTC Auto"), ("Energy Regen", "38%", "Braking Grid")],
                "Dispatch Frequency", "Headway Cushion", "Math.exp(-p2 * t * 0.22) * Math.sin(p1 * t + phase)"
            ),
        },
        # --- 2 HELD-OUT VALIDATION SYSTEMS (For Proposal 27 Web-CE Gate!) ---
        {
            "split": "val", "id": "val_greenhouse_telemetry",
            "prompt": "Build a complete standalone HTML5/CSS3/JS botanical greenhouse climate telemetry dashboard with dark emerald aesthetic, live canvas curve, and sliders. Output pure HTML starting with <!DOCTYPE html>.",
            "html": make_dark_telemetry_page(
                "VERDANT DOME", "Controlled-Environment Botanical Telemetry", "#07130e", "rgba(12, 30, 22, 0.82)",
                "#34d399", "#38bdf8",
                [("Humidity", "74%", "Optimal"), ("CO2 Level", "820 ppm", "Enriched"), ("PAR Light", "480 umol", "Full Spectrum"), ("Water Loop", "96%", "Closed")],
                "Cycle Rate", "Damping", "Math.exp(-p2 * t * 0.20) * Math.sin(p1 * t + phase)"
            ),
        },
        {
            "split": "val", "id": "val_nordic_bookstore",
            "prompt": "Create a complete standalone HTML5/CSS3/JS minimalist Nordic art bookstore portfolio with ivory palette, editorial grid, geometric SVG cards, and filter tabs. Output pure HTML starting with <!DOCTYPE html>.",
            "html": make_editorial_gallery_page(
                "FJORD EDITIONS", "Independent Art Monographs & Design Press",
                "#f6f3ec", "#ffffff", "#1d1c1a", "#6b6760", "#2f5d62",
                [
                    ("Timber & Daylight", "Monograph", "Collected essays on Nordic pavilion craft and acoustic warmth."),
                    ("Paper Geometry", "Design", "Folding plates examining tactile bookbinding and grid harmony."),
                    ("Silent Harbors", "Essay", "Visual journal documenting winter maritime light."),
                    ("Type & Stone", "Monograph", "Historical survey of carved inscriptions and serif proportions."),
                ]
            ),
        },
    ]

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tr = sum(1 for r in records if r["split"] == "train")
    va = sum(1 for r in records if r["split"] == "val")
    tot_kb = sum(len(r["html"].encode("utf-8")) for r in records) / 1024.0
    print(f"Wrote {OUT_PATH}: train={tr} val={va} total_html={tot_kb:.1f} KB")


if __name__ == "__main__":
    main()

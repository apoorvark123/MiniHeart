"""Interactive Three.js viewer for assets/3d/realistic_human_heart.glb.

Features:
- Anatomically guided GPU morph-target lub-dub heartbeat at ~72 BPM
- Synchronized Web Audio API stethoscope-style LUB-DUB sound (muted by default)
- Smooth automatic rotation, mouse drag/zoom, and mobile touch controls
- Realistic studio lighting, soft shadows, clean white & teal medical styling
- Automatic fallback to assets/anatomical-heart-3d.jpg on any load/WebGL failure
"""

from __future__ import annotations

import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
GLB_SOURCE_PATH = BASE_DIR / "assets" / "3d" / "realistic_human_heart.glb"
STATIC_GLB_PATH = BASE_DIR / "static" / "3d" / "realistic_human_heart.glb"
STATIC_GLB_REL_URL = "app/static/3d/realistic_human_heart.glb"

THREE_VERSION = "0.170.0"


def ensure_static_heart_model() -> bool:
    """Copy the tracked GLB into Streamlit's static serving directory if needed.

    Keeps a single GLB tracked in Git (`assets/3d/realistic_human_heart.glb`)
    while allowing the browser to stream the raw binary over HTTP with caching
    instead of inflating every Streamlit rerun with base64 data.
    """
    if not GLB_SOURCE_PATH.exists():
        return False

    STATIC_GLB_PATH.parent.mkdir(parents=True, exist_ok=True)
    src_stat = GLB_SOURCE_PATH.stat()
    needs_copy = (
        not STATIC_GLB_PATH.exists()
        or STATIC_GLB_PATH.stat().st_size != src_stat.st_size
        or STATIC_GLB_PATH.stat().st_mtime < src_stat.st_mtime
    )
    if needs_copy:
        shutil.copy2(GLB_SOURCE_PATH, STATIC_GLB_PATH)
    return True


def build_heart_viewer_html(
    fallback_image_uri: str,
    *,
    force_fallback_url: str | None = None,
) -> str:
    """Return self-contained HTML for the responsive Three.js beating heart viewer.

    Args:
        fallback_image_uri: Base64 data URI for `assets/anatomical-heart-3d.jpg`.
        force_fallback_url: Optional override URL (useful for automated fallback tests).
    """
    glb_rel_url = force_fallback_url if force_fallback_url is not None else STATIC_GLB_REL_URL
    safe_fallback = fallback_image_uri.replace('"', "&quot;")
    safe_glb_rel = glb_rel_url.replace('"', '\\"')

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  :root {{
    --bg: #FCFBF8;
    --accent: #1B4332;
    --accent-soft: rgba(45, 106, 79, 0.12);
    --accent-border: rgba(27, 67, 50, 0.22);
    --ink: #1C2621;
    --muted: #5F6E66;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  html, body {{
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: var(--bg);
    font-family: Inter, "Segoe UI", system-ui, -apple-system, sans-serif;
    user-select: none;
    -webkit-user-select: none;
  }}
  #viewer-root {{
    position: relative;
    width: 100%;
    height: 100%;
    background: radial-gradient(circle at 50% 40%, #FFFEFB 0%, #F6F8F3 52%, #E6EFE8 100%);
    overflow: hidden;
    touch-action: none;
  }}
  #scene-canvas {{
    display: block;
    width: 100%;
    height: 100%;
    outline: none;
    cursor: grab;
    opacity: 0;
    transition: opacity 0.45s ease;
    touch-action: none;
  }}
  #scene-canvas:active {{
    cursor: grabbing;
  }}
  #scene-canvas.ready {{
    opacity: 1;
  }}

  /* Loading overlay */
  #loader-overlay {{
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 12px;
    background: radial-gradient(circle at 50% 42%, #FFFEFB 0%, #F4F7F3 100%);
    z-index: 4;
    transition: opacity 0.35s ease, visibility 0.35s ease;
  }}
  #loader-overlay.hidden {{
    opacity: 0;
    visibility: hidden;
    pointer-events: none;
  }}
  .spinner {{
    width: 38px;
    height: 38px;
    border-radius: 50%;
    border: 3px solid var(--accent-soft);
    border-top-color: var(--accent);
    animation: spin 0.85s linear infinite;
  }}
  @keyframes spin {{
    to {{ transform: rotate(360deg); }}
  }}
  .loader-label {{
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--accent);
  }}
  .loader-progress {{
    width: 148px;
    height: 4px;
    border-radius: 999px;
    background: rgba(27, 67, 50, 0.12);
    overflow: hidden;
  }}
  .loader-progress-bar {{
    width: 8%;
    height: 100%;
    border-radius: 999px;
    background: var(--accent);
    transition: width 0.2s ease;
  }}

  /* Floating subtle teal controls */
  .controls {{
    position: absolute;
    top: 12px;
    right: 12px;
    display: flex;
    flex-wrap: wrap;
    justify-content: flex-end;
    gap: 6px;
    z-index: 5;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.35s ease;
  }}
  .controls.ready {{
    opacity: 1;
    pointer-events: auto;
  }}
  .ctrl-btn {{
    appearance: none;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    border: 1px solid var(--accent-border);
    background: rgba(255, 255, 255, 0.90);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    color: var(--accent);
    border-radius: 999px;
    padding: 5px 10px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.02em;
    cursor: pointer;
    box-shadow: 0 2px 8px rgba(20, 33, 43, 0.08);
    transition: background 0.18s ease, transform 0.15s ease, border-color 0.18s ease, color 0.18s ease;
  }}
  .ctrl-btn svg {{
    width: 13px;
    height: 13px;
    flex-shrink: 0;
  }}
  .ctrl-btn:hover {{
    background: #FFFFFF;
    border-color: var(--accent);
    transform: translateY(-1px);
  }}
  .ctrl-btn.active {{
    background: var(--accent);
    color: #FFFFFF;
    border-color: var(--accent);
  }}

  /* Small floating glassmorphic medical info cards (real verified specs) */
  .float-card {{
    position: absolute;
    padding: 8px 11px;
    border-radius: 12px;
    background: rgba(255, 254, 251, 0.86);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(27, 67, 50, 0.14);
    box-shadow: 0 10px 24px -16px rgba(20, 42, 33, 0.28);
    z-index: 5;
    pointer-events: none;
    opacity: 0;
    transform: translateY(8px);
    transition: opacity 0.55s ease, transform 0.55s ease;
  }}
  .float-card.ready {{
    opacity: 1;
    transform: translateY(0);
  }}
  .float-card-label {{
    display: block;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #2D6A4F;
    margin-bottom: 1px;
  }}
  .float-card-val {{
    display: block;
    font-size: 11.5px;
    font-weight: 700;
    color: #1C2621;
    line-height: 1.2;
    white-space: nowrap;
  }}
  .float-card.fc-tl {{
    top: 52px;
    left: 14px;
    animation: fcDriftA 5.8s ease-in-out infinite;
  }}
  .float-card.fc-bl {{
    bottom: 46px;
    left: 14px;
    animation: fcDriftB 6.4s ease-in-out infinite;
  }}
  .float-card.fc-br {{
    bottom: 46px;
    right: 14px;
    animation: fcDriftA 6.9s ease-in-out infinite reverse;
  }}
  @keyframes fcDriftA {{
    0%, 100% {{ margin-top: 0px; }}
    50% {{ margin-top: -5px; }}
  }}
  @keyframes fcDriftB {{
    0%, 100% {{ margin-bottom: 0px; }}
    50% {{ margin-bottom: 5px; }}
  }}
  @media (max-width: 560px) {{
    .float-card {{
      display: none;
    }}
  }}

  .hint-pill {{
    position: absolute;
    bottom: 10px;
    left: 50%;
    transform: translateX(-50%);
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.88);
    border: 1px solid rgba(27, 67, 50, 0.14);
    color: var(--muted);
    font-size: 10.5px;
    font-weight: 500;
    letter-spacing: 0.02em;
    white-space: nowrap;
    z-index: 5;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.4s ease;
  }}
  .hint-pill.ready {{
    opacity: 1;
  }}

  .mode-badge {{
    position: absolute;
    top: 12px;
    left: 12px;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.90);
    border: 1px solid rgba(27, 67, 50, 0.16);
    color: var(--accent);
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    z-index: 5;
    transition: border-color 0.18s ease, box-shadow 0.18s ease;
  }}
  .mode-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent);
    transition: transform 0.09s ease, opacity 0.09s ease, background-color 0.12s ease;
  }}
  .mode-badge.beat-lub .mode-dot {{
    transform: scale(1.42);
    background: #2D6A4F;
  }}
  .mode-badge.beat-dub .mode-dot {{
    transform: scale(1.24);
    background: #1B4332;
  }}

  /* Subtle phase readout pill near bottom-left when ready */
  .phase-pill {{
    position: absolute;
    bottom: 10px;
    left: 12px;
    padding: 3px 8px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.86);
    border: 1px solid rgba(27, 67, 50, 0.14);
    color: var(--accent);
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    z-index: 5;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.35s ease, background 0.15s ease;
  }}
  .phase-pill.ready {{
    opacity: 1;
  }}
  .phase-pill.active-phase {{
    background: rgba(27, 67, 50, 0.12);
    border-color: rgba(27, 67, 50, 0.30);
  }}

  @media (max-width: 520px) {{
    .phase-pill {{
      display: none;
    }}
    .mode-badge {{
      top: 8px;
      left: 8px;
      padding: 3px 8px;
      font-size: 9.5px;
    }}
    .controls {{
      top: 8px;
      right: 8px;
      gap: 4px;
      max-width: calc(100% - 120px);
    }}
    .ctrl-btn {{
      padding: 4px 7px;
      font-size: 10px;
    }}
    /* Small floating glassmorphic medical info cards (real verified specs) */
  .float-card {{
    position: absolute;
    padding: 8px 11px;
    border-radius: 12px;
    background: rgba(255, 254, 251, 0.86);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(27, 67, 50, 0.14);
    box-shadow: 0 10px 24px -16px rgba(20, 42, 33, 0.28);
    z-index: 5;
    pointer-events: none;
    opacity: 0;
    transform: translateY(8px);
    transition: opacity 0.55s ease, transform 0.55s ease;
  }}
  .float-card.ready {{
    opacity: 1;
    transform: translateY(0);
  }}
  .float-card-label {{
    display: block;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #2D6A4F;
    margin-bottom: 1px;
  }}
  .float-card-val {{
    display: block;
    font-size: 11.5px;
    font-weight: 700;
    color: #1C2621;
    line-height: 1.2;
    white-space: nowrap;
  }}
  .float-card.fc-tl {{
    top: 52px;
    left: 14px;
    animation: fcDriftA 5.8s ease-in-out infinite;
  }}
  .float-card.fc-bl {{
    bottom: 46px;
    left: 14px;
    animation: fcDriftB 6.4s ease-in-out infinite;
  }}
  .float-card.fc-br {{
    bottom: 46px;
    right: 14px;
    animation: fcDriftA 6.9s ease-in-out infinite reverse;
  }}
  @keyframes fcDriftA {{
    0%, 100% {{ margin-top: 0px; }}
    50% {{ margin-top: -5px; }}
  }}
  @keyframes fcDriftB {{
    0%, 100% {{ margin-bottom: 0px; }}
    50% {{ margin-bottom: 5px; }}
  }}
  @media (max-width: 560px) {{
    .float-card {{
      display: none;
    }}
  }}

  .hint-pill {{
      font-size: 9.5px;
      padding: 3px 8px;
      bottom: 8px;
    }}
  }}

  /* Fallback static image */
  #fallback-view {{
    position: absolute;
    inset: 0;
    display: none;
    align-items: center;
    justify-content: center;
    background: #FFFFFF;
    z-index: 6;
  }}
  #fallback-view.active {{
    display: flex;
  }}
  #fallback-view img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }}
  .fallback-note {{
    position: absolute;
    bottom: 10px;
    left: 12px;
    padding: 4px 9px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.90);
    border: 1px solid rgba(27, 67, 50, 0.18);
    color: var(--muted);
    font-size: 10px;
    font-weight: 600;
  }}
</style>
</head>
<body>
<div id="viewer-root" aria-label="Interactive beating 3D anatomical human heart model at 72 BPM">
  <div class="mode-badge" id="mode-badge">
    <span class="mode-dot" aria-hidden="true"></span>
    <span id="badge-text">72 BPM · 3D</span>
  </div>

  <div class="controls" id="controls">
    <button type="button" class="ctrl-btn" id="btn-sound" aria-pressed="false" title="Enable or disable synchronized 72 BPM lub-dub heartbeat sound">
      <svg id="icon-sound-off" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
        <line x1="23" y1="9" x2="17" y2="15"></line>
        <line x1="17" y1="9" x2="23" y2="15"></line>
      </svg>
      <svg id="icon-sound-on" style="display:none;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
        <path d="M15.54 8.46a5 5 0 0 1 0 7.07"></path>
        <path d="M19.07 4.93a10 10 0 0 1 0 14.14"></path>
      </svg>
      <span id="sound-label">Enable Sound</span>
    </button>
    <button type="button" class="ctrl-btn active" id="btn-rotate" aria-pressed="true" title="Toggle automatic rotation">Pause</button>
    <button type="button" class="ctrl-btn" id="btn-reset" title="Reset camera view">Reset</button>
  </div>

  <canvas id="scene-canvas"></canvas>

  <div class="phase-pill" id="phase-pill">Diastole &middot; Audio: Muted</div>
  <div class="float-card fc-tl" id="fc-tl">
    <span class="float-card-label">Acoustic Input</span>
    <span class="float-card-val">2 kHz &middot; Mono WAV</span>
  </div>
  <div class="float-card fc-bl" id="fc-bl">
    <span class="float-card-label">Model Size</span>
    <span class="float-card-val">27,857 Params</span>
  </div>
  <div class="float-card fc-br" id="fc-br">
    <span class="float-card-label">Cardiac Cycle</span>
    <span class="float-card-val">LUB &middot; DUB &middot; 72 BPM</span>
  </div>

  <div class="hint-pill" id="hint-pill">Drag to rotate &middot; Scroll or pinch to zoom</div>

  <div id="loader-overlay">
    <div class="spinner" aria-hidden="true"></div>
    <div class="loader-label" id="loader-label">Loading 3D Heart Model</div>
    <div class="loader-progress" aria-hidden="true">
      <div class="loader-progress-bar" id="loader-bar"></div>
    </div>
  </div>

  <div id="fallback-view" role="img" aria-label="Anatomical human heart fallback image">
    <img src="{safe_fallback}" alt="3D anatomical render of the human heart" />
    <span class="fallback-note" id="fallback-note">Static preview</span>
  </div>
</div>

<!-- Classic fallback controller (runs even if CDN/ES modules fail offline) -->
<script>
  window.__hsViewerReady = false;
  window.__hsShowFallback = function (reason) {{
    if (window.__hsViewerReady) return;
    var fb = document.getElementById("fallback-view");
    var loader = document.getElementById("loader-overlay");
    var badge = document.getElementById("mode-badge");
    var controls = document.getElementById("controls");
    var hint = document.getElementById("hint-pill");
    var phase = document.getElementById("phase-pill");
    var note = document.getElementById("fallback-note");
    if (loader) loader.classList.add("hidden");
    if (controls) controls.classList.remove("ready");
    if (hint) hint.classList.remove("ready");
    if (phase) phase.classList.remove("ready");
    document.querySelectorAll(".float-card").forEach(function (c) {{ c.classList.remove("ready"); }});
    if (badge) badge.style.display = "none";
    if (note && reason) note.textContent = reason;
    if (fb) fb.classList.add("active");
  }};

  window.__hsWatchdog = setTimeout(function () {{
    if (!window.__hsViewerReady) {{
      window.__hsShowFallback("Static preview (3D timed out)");
    }}
  }}, 15000);

  window.addEventListener("error", function () {{
    if (!window.__hsViewerReady) {{
      window.__hsShowFallback("Static preview");
    }}
  }});
</script>

<script type="importmap">
{{
  "imports": {{
    "three": "https://cdn.jsdelivr.net/npm/three@{THREE_VERSION}/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@{THREE_VERSION}/examples/jsm/"
  }}
}}
</script>

<script type="module">
  import * as THREE from "three";
  import {{ OrbitControls }} from "three/addons/controls/OrbitControls.js";
  import {{ GLTFLoader }} from "three/addons/loaders/GLTFLoader.js";
  import {{ RoomEnvironment }} from "three/addons/environments/RoomEnvironment.js";

  const root = document.getElementById("viewer-root");
  const canvas = document.getElementById("scene-canvas");
  const loaderOverlay = document.getElementById("loader-overlay");
  const loaderBar = document.getElementById("loader-bar");
  const loaderLabel = document.getElementById("loader-label");
  const controlsWrap = document.getElementById("controls");
  const hintPill = document.getElementById("hint-pill");
  const floatCards = document.querySelectorAll(".float-card");
  const modeBadge = document.getElementById("mode-badge");
  const phasePill = document.getElementById("phase-pill");
  const btnSound = document.getElementById("btn-sound");
  const soundLabel = document.getElementById("sound-label");
  const iconSoundOff = document.getElementById("icon-sound-off");
  const iconSoundOn = document.getElementById("icon-sound-on");
  const btnRotate = document.getElementById("btn-rotate");
  const btnReset = document.getElementById("btn-reset");

  // Resolve model URL relative to parent Streamlit origin
  let glbUrl = "{safe_glb_rel}";
  try {{
    const parentOrigin = window.parent.location.origin;
    if (parentOrigin && parentOrigin !== "null") {{
      glbUrl = new URL("{safe_glb_rel}", parentOrigin + "/").href;
    }}
  }} catch (_err) {{
    glbUrl = "/{safe_glb_rel}";
  }}

  function hasWebGL() {{
    try {{
      const test = document.createElement("canvas");
      return !!(window.WebGLRenderingContext && (test.getContext("webgl2") || test.getContext("webgl")));
    }} catch (_e) {{
      return false;
    }}
  }}

  // -------------------------------------------------------------------------
  // Synchronized 72 BPM Physiological Cardiac Cycle (Single Master Clock)
  // -------------------------------------------------------------------------
  const BPM = 72;
  const BEAT_PERIOD = 60 / BPM; // 0.83333 seconds per cycle
  const LUB_TRIGGER = 0.015;    // S1 onset (AV valve closure)
  const DUB_TRIGGER = 0.295;    // S2 onset (semilunar valve closure)

  function smoothstep(edge0, edge1, x) {{
    const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
    return t * t * (3 - 2 * t);
  }}

  /**
   * Returns anatomical morph displacement weight in [-0.34, +1.00]
   * and current cycle phase label for time t in [0, BEAT_PERIOD).
   * - LUB (0.00 - 0.14s): smooth rapid ventricular expansion (+1.0 peak)
   * - Systolic contraction (0.14 - 0.28s): natural contraction below baseline (-0.30)
   * - DUB (0.28 - 0.41s): smaller crisper rebound (+0.52) & contraction (-0.18)
   * - Diastolic pause (0.41 - 0.833s): calm return to resting baseline (0.0)
   */
  function evaluateCardiacCycle(t) {{
    let amp = 0;
    let phase = "Diastole";

    if (t < 0.055) {{
      // Rapid LUB rise (expansion)
      const u = smoothstep(0.0, 0.055, t);
      amp = u * 1.0;
      phase = "LUB · S1";
    }} else if (t < 0.145) {{
      // LUB fall transitioning smoothly toward systolic contraction
      const u = smoothstep(0.055, 0.145, t);
      amp = 1.0 - 1.28 * u; // +1.0 -> -0.28
      phase = t < 0.105 ? "LUB · S1" : "Contraction";
    }} else if (t < 0.245) {{
      // Sustained natural systolic contraction
      const u = smoothstep(0.145, 0.245, t);
      amp = -0.28 - 0.04 * Math.sin(u * Math.PI);
      phase = "Contraction";
    }} else if (t < 0.305) {{
      // DUB onset (secondary rebound expansion)
      const u = smoothstep(0.245, 0.305, t);
      amp = -0.28 + 0.80 * u; // -0.28 -> +0.52
      phase = "DUB · S2";
    }} else if (t < 0.395) {{
      // DUB relaxation into brief post-S2 contraction
      const u = smoothstep(0.305, 0.395, t);
      amp = 0.52 - 0.70 * u; // +0.52 -> -0.18
      phase = "DUB · S2";
    }} else if (t < 0.56) {{
      // Smooth elastic relaxation to resting diastolic baseline
      const u = smoothstep(0.395, 0.56, t);
      amp = -0.18 * (1 - u);
      phase = "Diastole";
    }} else {{
      // Calm diastolic pause between beats
      amp = 0;
      phase = "Diastole";
    }}

    return {{ amp, phase }};
  }}

  // -------------------------------------------------------------------------
  // Web Audio API Audible Stethoscope Synthesizer (Muted Until User Clicks)
  // Uses psychoacoustic harmonics so LUB-DUB is clearly audible on laptop
  // speakers, phone speakers, and headphones without harsh electronic tones.
  // -------------------------------------------------------------------------
  let audioCtx = null;
  let masterFilter = null;
  let compressor = null;
  let masterGain = null;
  let analyser = null;
  let noiseBuffer = null;
  let soundEnabled = false;
  let audioBlocked = false;
  let currentPhaseLabel = "Diastole";

  const audioDebug = {{
    ctxState: "uninitialized",
    soundEnabled: false,
    lubCount: 0,
    dubCount: 0,
    lastTrigger: null,
    peakAmplitude: 0,
  }};
  window.__hsAudioDebug = audioDebug;

  // Cleanup prior loop / audio on Streamlit reruns or iframe unloads
  if (typeof window.__hsCleanup === "function") {{
    try {{ window.__hsCleanup(); }} catch (_err) {{}}
  }}
  window.__hsCleanup = function () {{
    if (window.__hsRafId) {{
      cancelAnimationFrame(window.__hsRafId);
      window.__hsRafId = null;
    }}
    soundEnabled = false;
    if (audioCtx && audioCtx.state !== "closed") {{
      try {{ audioCtx.close(); }} catch (_err) {{}}
    }}
    audioCtx = null;
  }};
  window.addEventListener("pagehide", window.__hsCleanup);
  window.addEventListener("beforeunload", window.__hsCleanup);

  function updateAudioUi() {{
    const isActuallyOn = soundEnabled && audioCtx && audioCtx.state === "running";
    const statusText = audioBlocked
      ? "Blocked"
      : isActuallyOn
      ? "Enabled"
      : "Muted";
    btnSound.classList.toggle("active", Boolean(isActuallyOn));
    btnSound.setAttribute("aria-pressed", String(Boolean(isActuallyOn)));
    soundLabel.textContent = isActuallyOn ? "Disable Sound" : "Enable Sound";
    iconSoundOn.style.display = isActuallyOn ? "block" : "none";
    iconSoundOff.style.display = isActuallyOn ? "none" : "block";
    phasePill.textContent = `${{currentPhaseLabel}} · Audio: ${{statusText}}`;
    audioDebug.ctxState = audioCtx ? audioCtx.state : "uninitialized";
    audioDebug.soundEnabled = Boolean(isActuallyOn);
  }}

  function ensureAudioEngine() {{
    if (audioCtx && audioCtx.state !== "closed") return audioCtx;
    const AudioCtor = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtor) return null;

    audioCtx = new AudioCtor();

    // Gentle low-pass filter at 440 Hz keeps the sound warm & organic while
    // preserving audible upper body harmonics for laptop/phone speakers.
    masterFilter = audioCtx.createBiquadFilter();
    masterFilter.type = "lowpass";
    masterFilter.frequency.value = 440;
    masterFilter.Q.value = 0.7;

    // Soft dynamics compressor boosts perceived loudness without clipping.
    compressor = audioCtx.createDynamicsCompressor();
    compressor.threshold.value = -16;
    compressor.knee.value = 14;
    compressor.ratio.value = 4;
    compressor.attack.value = 0.004;
    compressor.release.value = 0.14;

    masterGain = audioCtx.createGain();
    masterGain.gain.value = 1.15;

    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 256;

    masterFilter.connect(compressor);
    compressor.connect(masterGain);
    masterGain.connect(analyser);
    analyser.connect(audioCtx.destination);

    // Pre-generate short noise buffer for soft valve-closure acoustic texture
    const len = Math.floor(audioCtx.sampleRate * 0.24);
    noiseBuffer = audioCtx.createBuffer(1, len, audioCtx.sampleRate);
    const ch = noiseBuffer.getChannelData(0);
    for (let i = 0; i < len; i++) {{
      ch[i] = (Math.random() * 2 - 1) * 0.7;
    }}

    audioCtx.onstatechange = () => {{
      if (audioCtx && audioCtx.state === "suspended" && soundEnabled) {{
        audioBlocked = true;
      }} else if (audioCtx && audioCtx.state === "running") {{
        audioBlocked = false;
      }}
      updateAudioUi();
    }};

    return audioCtx;
  }}

  function unlockAudioContext(ctx) {{
    // Silent 1-sample unlock buffer ensures iframe/Safari/Chrome unlock immediately
    const buf = ctx.createBuffer(1, 1, 22050);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    src.start(0);
  }}

  function sampleOutputPeak() {{
    if (!analyser) return;
    const data = new Float32Array(analyser.fftSize);
    analyser.getFloatTimeDomainData(data);
    let peak = 0;
    for (let i = 0; i < data.length; i++) {{
      const a = Math.abs(data[i]);
      if (a > peak) peak = a;
    }}
    if (peak > audioDebug.peakAmplitude) {{
      audioDebug.peakAmplitude = Number(peak.toFixed(4));
    }}
  }}

  function playHeartThump(kind) {{
    if (!soundEnabled || !audioCtx || audioCtx.state !== "running") return;
    const now = audioCtx.currentTime;
    const isLub = kind === "lub";

    // Psychoacoustic frequencies clearly audible on both laptop speakers & headphones
    const startFreq = isLub ? 92 : 128;
    const endFreq = isLub ? 56 : 78;
    const duration = isLub ? 0.165 : 0.120;
    const peakGain = isLub ? 0.92 : 0.74;

    // 1. Primary low myocardial thump (sine)
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(startFreq, now);
    osc.frequency.exponentialRampToValueAtTime(endFreq, now + duration);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peakGain, now + (isLub ? 0.014 : 0.010));
    gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);

    osc.connect(gain);
    gain.connect(masterFilter);
    osc.start(now);
    osc.stop(now + duration + 0.02);

    // 2. Audible second harmonic (soft triangle) so small speakers reproduce deep beat
    const harm = audioCtx.createOscillator();
    const harmGain = audioCtx.createGain();
    harm.type = "triangle";
    harm.frequency.setValueAtTime(startFreq * 2.0, now);
    harm.frequency.exponentialRampToValueAtTime(endFreq * 2.0, now + duration);

    harmGain.gain.setValueAtTime(0.0001, now);
    harmGain.gain.linearRampToValueAtTime(peakGain * 0.48, now + 0.012);
    harmGain.gain.exponentialRampToValueAtTime(0.0001, now + duration * 0.90);

    harm.connect(harmGain);
    harmGain.connect(masterFilter);
    harm.start(now);
    harm.stop(now + duration + 0.02);

    // 3. Soft band-limited valve-closure transient
    if (noiseBuffer) {{
      const noise = audioCtx.createBufferSource();
      noise.buffer = noiseBuffer;
      const bp = audioCtx.createBiquadFilter();
      bp.type = "bandpass";
      bp.frequency.value = isLub ? 150 : 220;
      bp.Q.value = isLub ? 1.2 : 1.35;

      const nGain = audioCtx.createGain();
      nGain.gain.setValueAtTime(0.0001, now);
      nGain.gain.linearRampToValueAtTime(isLub ? 0.36 : 0.28, now + 0.007);
      nGain.gain.exponentialRampToValueAtTime(0.0001, now + duration * 0.70);

      noise.connect(bp);
      bp.connect(nGain);
      nGain.connect(masterFilter);
      noise.start(now);
      noise.stop(now + duration * 0.80);
    }}

    if (isLub) audioDebug.lubCount += 1;
    else audioDebug.dubCount += 1;
    audioDebug.lastTrigger = kind;
  }}

  btnSound.addEventListener("click", async () => {{
    const ctx = ensureAudioEngine();
    if (!ctx) {{
      soundLabel.textContent = "Audio Unavailable";
      btnSound.disabled = true;
      return;
    }}

    if (!soundEnabled) {{
      try {{
        unlockAudioContext(ctx);
        if (ctx.state === "suspended") {{
          await ctx.resume();
        }}
        if (ctx.state === "running") {{
          soundEnabled = true;
          audioBlocked = false;
          // Immediate audible confirmation beat so user knows audio works
          playHeartThump("lub");
        }} else {{
          soundEnabled = false;
          audioBlocked = true;
        }}
      }} catch (_e) {{
        soundEnabled = false;
        audioBlocked = true;
      }}
    }} else {{
      soundEnabled = false;
      audioBlocked = false;
    }}
    updateAudioUi();
  }});

  // -------------------------------------------------------------------------
  // Anatomical GPU Morph Target Builder (Runs Once at Model Load)
  // -------------------------------------------------------------------------
  function buildAnatomicalMorphTarget(mesh) {{
    const geom = mesh.geometry;
    const pos = geom.attributes.position;
    if (!pos) return false;

    geom.computeBoundingBox();
    const bb = geom.boundingBox;
    const minY = bb.min.y;
    const maxY = bb.max.y;
    const height = Math.max(maxY - minY, 1e-4);
    const cx = (bb.min.x + bb.max.x) * 0.5;
    const cy = minY + height * 0.36; // anatomical ventricular centroid
    const cz = (bb.min.z + bb.max.z) * 0.5;

    const target = new Float32Array(pos.count * 3);

    for (let i = 0; i < pos.count; i++) {{
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);

      // Normalized vertical position: 0 = apex (bottom), 1 = great vessels (top)
      const yNorm = (y - minY) / height;

      // Fullest expansion/contraction across ventricles & mid-myocardium (0.14–0.66).
      // Great vessels (aortic arch, vena cava) above yNorm ~0.78 stay nearly anchored.
      const lowerMask = smoothstep(0.02, 0.24, yNorm);
      const upperFade = 1.0 - smoothstep(0.60, 0.88, yNorm);
      const ventricularWeight = 0.10 + 0.90 * (0.28 + 0.72 * lowerMask) * upperFade;

      // Directional radial outward vector from ventricular center
      const dx = x - cx;
      const dy = y - cy;
      const dz = z - cz;

      // Real hearts expand more laterally & anterior-posteriorly than vertically
      const radialStrength = 0.056 * ventricularWeight;
      const verticalStrength = 0.022 * ventricularWeight;

      target[i * 3]     = x + dx * radialStrength;
      target[i * 3 + 1] = y + dy * verticalStrength;
      target[i * 3 + 2] = z + dz * radialStrength * 1.12;
    }}

    const morphAttr = new THREE.BufferAttribute(target, 3);
    morphAttr.name = "heartbeat_expansion";
    geom.morphAttributes.position = [morphAttr];
    geom.morphTargetsRelative = false;

    mesh.updateMorphTargets();
    if (mesh.material) {{
      mesh.material.needsUpdate = true;
    }}
    return mesh.morphTargetInfluences && mesh.morphTargetInfluences.length > 0;
  }}

  if (!hasWebGL()) {{
    window.__hsShowFallback("Static preview (WebGL unavailable)");
  }} else {{
    const renderer = new THREE.WebGLRenderer({{
      canvas,
      antialias: true,
      alpha: true,
      powerPreference: "high-performance",
    }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    const scene = new THREE.Scene();
    scene.background = null;

    // Realistic studio IBL reflections for moist anatomical tissue
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envTexture = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTexture;
    scene.environmentIntensity = 0.72;

    const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 100);
    const defaultTarget = new THREE.Vector3(0, 0, 0);
    let defaultCameraPos = new THREE.Vector3(0, 0.2, 5.4);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.065;
    controls.enablePan = false;
    controls.enableZoom = true;
    controls.rotateSpeed = 0.85;
    controls.zoomSpeed = 0.85;
    controls.autoRotate = true;
    controls.autoRotateSpeed = 1.15;
    controls.touches = {{
      ONE: THREE.TOUCH.ROTATE,
      TWO: THREE.TOUCH.DOLLY_ROTATE,
    }};

    let userAutoRotateEnabled = true;
    let resumeTimer = null;

    controls.addEventListener("start", () => {{
      if (resumeTimer) clearTimeout(resumeTimer);
      controls.autoRotate = false;
    }});
    controls.addEventListener("end", () => {{
      if (!userAutoRotateEnabled) return;
      if (resumeTimer) clearTimeout(resumeTimer);
      resumeTimer = setTimeout(() => {{
        if (userAutoRotateEnabled) controls.autoRotate = true;
      }}, 2500);
    }});

    // Studio three-point lighting with subtle muted emerald rim accent
    const hemiLight = new THREE.HemisphereLight(0xfcfbf7, 0xdfe8e1, 0.92);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfffaf2, 1.9);
    keyLight.position.set(3.2, 4.8, 4.2);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.camera.near = 1;
    keyLight.shadow.camera.far = 16;
    const d = 3.2;
    keyLight.shadow.camera.left = -d;
    keyLight.shadow.camera.right = d;
    keyLight.shadow.camera.top = d;
    keyLight.shadow.camera.bottom = -d;
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.radius = 4;
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xf2f6f2, 0.85);
    fillLight.position.set(-4.0, 1.5, 2.8);
    scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0x2d6a4f, 1.35);
    rimLight.position.set(-2.6, 3.0, -4.2);
    scene.add(rimLight);

    const rimLightWarm = new THREE.DirectionalLight(0x74a88b, 0.78);
    rimLightWarm.position.set(3.0, -1.2, -3.6);
    scene.add(rimLightWarm);

    // Subtle drifting botanical sage ambient particles behind the heart
    const pCount = 42;
    const pPos = new Float32Array(pCount * 3);
    for (let i = 0; i < pCount; i++) {{
      const theta = Math.random() * Math.PI * 2;
      const rad = 2.1 + Math.random() * 2.2;
      pPos[i * 3]     = Math.cos(theta) * rad;
      pPos[i * 3 + 1] = (Math.random() - 0.5) * 4.2;
      pPos[i * 3 + 2] = Math.sin(theta) * rad - 1.2;
    }}
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
    const pMat = new THREE.PointsMaterial({{
      color: 0x40916c,
      size: 0.055,
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
    }});
    const ambientParticles = new THREE.Points(pGeo, pMat);
    scene.add(ambientParticles);

    // Subtle soft shadow catcher underneath the heart
    const shadowPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(14, 14),
      new THREE.ShadowMaterial({{ opacity: 0.14, color: 0x1b4332 }})
    );
    shadowPlane.rotation.x = -Math.PI / 2;
    shadowPlane.position.y = -1.65;
    shadowPlane.receiveShadow = true;
    scene.add(shadowPlane);

    function resize() {{
      const w = root.clientWidth || 480;
      const h = root.clientHeight || 420;
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }}
    resize();
    window.addEventListener("resize", resize);
    if (window.ResizeObserver) {{
      new ResizeObserver(resize).observe(root);
    }}

    let baseScale = new THREE.Vector3(1, 1, 1);
    let baseModelY = 0;

    function frameModel(object) {{
      const box = new THREE.Box3().setFromObject(object);
      const size = box.getSize(new THREE.Vector3());
      const center = box.getCenter(new THREE.Vector3());

      // Recenter model at origin
      object.position.sub(center);

      // Normalize scale so tallest dimension is ~2.78 scene units
      const maxDim = Math.max(size.x, size.y, size.z) || 1;
      const scale = 3.22 / maxDim;
      object.scale.multiplyScalar(scale);
      baseScale.copy(object.scale);
      baseModelY = object.position.y;

      // Position floor shadow just below the heart base
      const scaledBox = new THREE.Box3().setFromObject(object);
      shadowPlane.position.y = scaledBox.min.y - 0.14;

      const sphere = scaledBox.getBoundingSphere(new THREE.Sphere());
      const fovRad = THREE.MathUtils.degToRad(camera.fov);
      const fitHeight = sphere.radius / Math.sin(fovRad / 2);
      const fitWidth = fitHeight / Math.max(camera.aspect, 0.7);
      const dist = Math.max(fitHeight, fitWidth) * 0.79;

      defaultCameraPos = new THREE.Vector3(0.0, 0.14, dist);
      camera.position.copy(defaultCameraPos);
      controls.target.copy(defaultTarget);
      controls.minDistance = sphere.radius * 1.45;
      controls.maxDistance = sphere.radius * 5.0;
      controls.update();
    }}

    btnRotate.addEventListener("click", () => {{
      userAutoRotateEnabled = !userAutoRotateEnabled;
      controls.autoRotate = userAutoRotateEnabled;
      btnRotate.textContent = userAutoRotateEnabled ? "Pause" : "Rotate";
      btnRotate.classList.toggle("active", userAutoRotateEnabled);
      btnRotate.setAttribute("aria-pressed", String(userAutoRotateEnabled));
    }});

    btnReset.addEventListener("click", () => {{
      camera.position.copy(defaultCameraPos);
      controls.target.copy(defaultTarget);
      controls.update();
    }});

    const gltfLoader = new GLTFLoader();
    gltfLoader.load(
      glbUrl,
      (gltf) => {{
        const model = gltf.scene;
        const morphMeshes = [];

        model.traverse((child) => {{
          if (child.isMesh) {{
            child.castShadow = true;
            child.receiveShadow = true;
            if (child.material) {{
              child.material.envMapIntensity = 0.85;
              child.material.needsUpdate = true;
            }}
            if (buildAnatomicalMorphTarget(child)) {{
              morphMeshes.push(child);
            }}
          }}
        }});

        scene.add(model);
        frameModel(model);

        window.__hsViewerReady = true;
        if (window.__hsWatchdog) clearTimeout(window.__hsWatchdog);

        loaderOverlay.classList.add("hidden");
        canvas.classList.add("ready");
        controlsWrap.classList.add("ready");
        hintPill.classList.add("ready");
        phasePill.classList.add("ready");
        floatCards.forEach((c) => c.classList.add("ready"));

        // Single master heartbeat clock synchronizing deformation + audio
        let prevTimeMs = performance.now();
        let cycleTime = 0;
        let lubFired = false;
        let dubFired = false;
        let lastPhase = "";
        let elapsedSec = 0;

        function animate(nowMs) {{
          window.__hsRafId = requestAnimationFrame(animate);

          // Clamp delta to avoid sudden bursts after background tab throttling
          const dt = Math.min((nowMs - prevTimeMs) * 0.001, 0.08);
          prevTimeMs = nowMs;

          cycleTime += dt;
          if (cycleTime >= BEAT_PERIOD) {{
            cycleTime %= BEAT_PERIOD;
            lubFired = false;
            dubFired = false;
          }}

          // Audio triggers locked directly to visual cycle timestamps
          if (!lubFired && cycleTime >= LUB_TRIGGER) {{
            lubFired = true;
            playHeartThump("lub");
          }}
          if (!dubFired && cycleTime >= DUB_TRIGGER) {{
            dubFired = true;
            playHeartThump("dub");
          }}

          if (soundEnabled) {{
            sampleOutputPeak();
          }}

          const {{ amp, phase }} = evaluateCardiacCycle(cycleTime);

          // Apply anatomical ventricular morph target deformation on GPU
          for (let i = 0; i < morphMeshes.length; i++) {{
            morphMeshes[i].morphTargetInfluences[0] = amp;
          }}

          // Subtle floating levitation + gentle particle drift (calm medical feel)
          elapsedSec += dt;
          const floatOffset = Math.sin(elapsedSec * 1.15) * 0.055;
          model.position.y = baseModelY + floatOffset;
          ambientParticles.rotation.y = elapsedSec * 0.045;
          ambientParticles.position.y = Math.sin(elapsedSec * 0.45) * 0.08;
          shadowPlane.material.opacity = 0.15 - floatOffset * 0.35;

          // Very subtle complementary anisotropic volume breathing (~1.0% - 1.4%)
          model.scale.set(
            baseScale.x * (1.0 + amp * 0.012),
            baseScale.y * (1.0 + amp * 0.006),
            baseScale.z * (1.0 + amp * 0.014)
          );

          // Subtle status badge & phase indicator sync
          if (phase !== lastPhase) {{
            lastPhase = phase;
            currentPhaseLabel = phase;
            const isBeat = phase !== "Diastole";
            phasePill.classList.toggle("active-phase", isBeat);
            modeBadge.classList.toggle("beat-lub", phase === "LUB · S1");
            modeBadge.classList.toggle("beat-dub", phase === "DUB · S2");
            updateAudioUi();
          }}

          controls.update();
          renderer.render(scene, camera);
        }}
        updateAudioUi();
        window.__hsRafId = requestAnimationFrame(animate);
      }},
      (xhr) => {{
        if (xhr.lengthComputable && xhr.total > 0) {{
          const pct = Math.min(98, Math.max(8, Math.round((xhr.loaded / xhr.total) * 100)));
          loaderBar.style.width = pct + "%";
          loaderLabel.textContent = "Loading 3D Heart · " + pct + "%";
        }}
      }},
      () => {{
        window.__hsShowFallback("Static preview (model unavailable)");
      }}
    );
  }}
</script>
</body>
</html>
"""

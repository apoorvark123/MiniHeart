"""Interactive Three.js viewer for assets/3d/realistic_human_heart.glb."""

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
    """Return self-contained HTML for the responsive Three.js heart viewer.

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
    --bg: #FFFFFF;
    --teal: #0F5C6E;
    --teal-soft: rgba(15, 92, 110, 0.10);
    --teal-border: rgba(15, 92, 110, 0.22);
    --ink: #14212B;
    --muted: #60717F;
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
    background: radial-gradient(circle at 50% 42%, #FFFFFF 0%, #F7FAFB 68%, #EFF5F7 100%);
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
    background: radial-gradient(circle at 50% 42%, #FFFFFF 0%, #F6FAFB 100%);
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
    border: 3px solid var(--teal-soft);
    border-top-color: var(--teal);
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
    color: var(--teal);
  }}
  .loader-progress {{
    width: 148px;
    height: 4px;
    border-radius: 999px;
    background: rgba(15, 92, 110, 0.12);
    overflow: hidden;
  }}
  .loader-progress-bar {{
    width: 8%;
    height: 100%;
    border-radius: 999px;
    background: var(--teal);
    transition: width 0.2s ease;
  }}

  /* Floating subtle teal controls */
  .controls {{
    position: absolute;
    top: 12px;
    right: 12px;
    display: flex;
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
    border: 1px solid var(--teal-border);
    background: rgba(255, 255, 255, 0.88);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    color: var(--teal);
    border-radius: 999px;
    padding: 5px 11px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.02em;
    cursor: pointer;
    box-shadow: 0 2px 8px rgba(20, 33, 43, 0.08);
    transition: background 0.18s ease, transform 0.15s ease, border-color 0.18s ease;
  }}
  .ctrl-btn:hover {{
    background: #FFFFFF;
    border-color: var(--teal);
    transform: translateY(-1px);
  }}
  .ctrl-btn.active {{
    background: var(--teal);
    color: #FFFFFF;
    border-color: var(--teal);
  }}

  .hint-pill {{
    position: absolute;
    bottom: 10px;
    left: 50%;
    transform: translateX(-50%);
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.86);
    border: 1px solid rgba(15, 92, 110, 0.14);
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
    background: rgba(255, 255, 255, 0.88);
    border: 1px solid rgba(15, 92, 110, 0.16);
    color: var(--teal);
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    z-index: 5;
  }}
  .mode-dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--teal);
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
    border: 1px solid rgba(15, 92, 110, 0.18);
    color: var(--muted);
    font-size: 10px;
    font-weight: 600;
  }}
</style>
</head>
<body>
<div id="viewer-root" aria-label="Interactive 3D anatomical human heart model">
  <div class="mode-badge" id="mode-badge">
    <span class="mode-dot" aria-hidden="true"></span>
    3D Anatomy
  </div>

  <div class="controls" id="controls">
    <button type="button" class="ctrl-btn active" id="btn-rotate" aria-pressed="true">Pause</button>
    <button type="button" class="ctrl-btn" id="btn-reset">Reset</button>
  </div>

  <canvas id="scene-canvas"></canvas>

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
    var note = document.getElementById("fallback-note");
    if (loader) loader.classList.add("hidden");
    if (controls) controls.classList.remove("ready");
    if (hint) hint.classList.remove("ready");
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
    renderer.toneMappingExposure = 1.08;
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
    controls.autoRotateSpeed = 1.25;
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

    // Studio three-point lighting with subtle teal rim accent
    const hemiLight = new THREE.HemisphereLight(0xfcfefe, 0xdce7ea, 0.9);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfffaf6, 1.9);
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

    const fillLight = new THREE.DirectionalLight(0xeef6f8, 0.85);
    fillLight.position.set(-4.0, 1.5, 2.8);
    scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0x0f5c6e, 1.15);
    rimLight.position.set(-2.2, 2.8, -4.5);
    scene.add(rimLight);

    // Subtle soft shadow catcher underneath the heart
    const shadowPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(14, 14),
      new THREE.ShadowMaterial({{ opacity: 0.14, color: 0x0f5c6e }})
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

    function frameModel(object) {{
      const box = new THREE.Box3().setFromObject(object);
      const size = box.getSize(new THREE.Vector3());
      const center = box.getCenter(new THREE.Vector3());

      // Recenter model at origin
      object.position.sub(center);

      // Normalize scale so tallest dimension is ~2.8 scene units
      const maxDim = Math.max(size.x, size.y, size.z) || 1;
      const scale = 2.8 / maxDim;
      object.scale.multiplyScalar(scale);

      // Position floor shadow just below the heart base
      const scaledBox = new THREE.Box3().setFromObject(object);
      shadowPlane.position.y = scaledBox.min.y - 0.12;

      const sphere = scaledBox.getBoundingSphere(new THREE.Sphere());
      const fovRad = THREE.MathUtils.degToRad(camera.fov);
      const fitHeight = sphere.radius / Math.sin(fovRad / 2);
      const fitWidth = fitHeight / Math.max(camera.aspect, 0.7);
      const dist = Math.max(fitHeight, fitWidth) * 0.92;

      defaultCameraPos = new THREE.Vector3(0.45, 0.25, dist);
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
        model.traverse((child) => {{
          if (child.isMesh) {{
            child.castShadow = true;
            child.receiveShadow = true;
            if (child.material) {{
              child.material.envMapIntensity = 0.85;
              child.material.needsUpdate = true;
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

        function animate() {{
          requestAnimationFrame(animate);
          controls.update();
          renderer.render(scene, camera);
        }}
        animate();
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

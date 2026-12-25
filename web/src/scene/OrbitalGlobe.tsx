import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type * as satellite from "satellite.js";
import type {
  CatalogObject,
  ConjunctionCandidate,
  GroundStation,
  HoveredSatInfo,
  LiveTelemetry,
  OemDivergenceTelemetry,
  OemOverlayState,
  OrbitFrame,
} from "../types";
import { latLonToSceneEcef, sceneEcefToLatLon } from "../lib/passUtils";
import { encodePickIdRgb, findNearestPickIdInPatch } from "../lib/picking";
import { getSoATransferables, packObjectsToSoA } from "../lib/shardLoader";
import { getSharedSgp4Worker, subscribeSgp4Worker } from "../lib/workerPool";
import {
  computeGmst,
  computeHorizonHalfAngleRad,
  initSatrec,
  propagateScenePosition,
  sampleGroundTrack,
  sampleOrbitTrack,
} from "../lib/orbitMath";
import {
  computeGpOemDivergence,
  oemStateToScene,
  sampleOemTrack,
} from "../lib/oemParser";
import {
  classifyObject,
  createMarkerTexture,
  createSpacecraftModel,
  disposeGroup,
  type ObjectClass,
} from "./spacecraftModels";

interface OrbitalGlobeProps {
  objects: CatalogObject[];
  visibleIds: Set<string> | null;
  simTimeRef: React.MutableRefObject<Date>;
  frame: OrbitFrame;
  followFocus: boolean;
  selectedId: string | null;
  selectedConjunction: ConjunctionCandidate | null;
  oemOverlay?: OemOverlayState | null;
  groundStation?: GroundStation | null;
  pickingGroundStation?: boolean;
  flyNonce: number;
  resetViewNonce: number;
  paused?: boolean;
  onSelectObject: (obj: CatalogObject | null) => void;
  onHoverObject?: (info: HoveredSatInfo | null) => void;
  onPickGroundStation?: (latDeg: number, lonDeg: number) => void;
  onTelemetryUpdate: (telemetry: LiveTelemetry | null) => void;
  onOemDivergenceUpdate?: (telemetry: OemDivergenceTelemetry | null) => void;
}

interface FleetSatMeta {
  obj: CatalogObject;
  kind: ObjectClass;
  globalIdx: number;
}

/** Bake a static Milky Way + deep-space sky gradient once at startup (zero per-frame FBM cost). */
function createBakedSkydomeTexture(): THREE.CanvasTexture {
  const width = 512;
  const height = 256;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    const img = ctx.createImageData(width, height);
    const data = img.data;
    const gx = 0.32;
    const gy = 0.52;
    const gz = -0.79;
    const gLen = Math.hypot(gx, gy, gz);
    const nx = gx / gLen;
    const ny = gy / gLen;
    const nz = gz / gLen;

    for (let py = 0; py < height; py++) {
      const v = py / (height - 1);
      const phi = v * Math.PI;
      const sinP = Math.sin(phi);
      const dy = Math.cos(phi);

      for (let px = 0; px < width; px++) {
        const u = px / width;
        const theta = u * Math.PI * 2;
        const dx = sinP * Math.cos(theta);
        const dz = sinP * Math.sin(theta);

        const skyT = 0.5 + 0.5 * dy;
        let r = 0.032 + (0.052 - 0.032) * skyT;
        let g = 0.048 + (0.078 - 0.048) * skyT;
        let b = 0.082 + (0.125 - 0.082) * skyT;

        const galLat = Math.abs(dx * nx + dy * ny + dz * nz);
        const band = Math.exp(-galLat * galLat * 14.0);
        // Fast deterministic trigonometric cloud modulation
        const cloud =
          0.5 +
          0.25 * Math.sin(dx * 7.3 + dy * 5.1) * Math.cos(dz * 6.7 - dx * 3.2) +
          0.18 * Math.sin(dx * 15.1 - dz * 11.4 + dy * 9.2);
        const cClamped = Math.max(0, Math.min(1, cloud));
        const mwScale = band * (0.42 + 0.42 * cClamped);
        r += (0.11 + (0.24 - 0.11) * cClamped) * mwScale;
        g += (0.16 + (0.27 - 0.16) * cClamped) * mwScale;
        b += (0.26 + (0.34 - 0.26) * cClamped) * mwScale;

        const idx = (py * width + px) * 4;
        data[idx] = Math.min(255, Math.round(r * 255));
        data[idx + 1] = Math.min(255, Math.round(g * 255));
        data[idx + 2] = Math.min(255, Math.round(b * 255));
        data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  return tex;
}

const COLOR_PAYLOAD = new THREE.Color("#7dd3fc");
const COLOR_DEBRIS = new THREE.Color("#d6a56e");
const COLOR_STATION = new THREE.Color("#f8fafc");
const COLOR_STALE = new THREE.Color("#f59e0b");
const COLOR_DIM = new THREE.Color("#293548");

const DEFAULT_CAM_POS = new THREE.Vector3(2.55, 1.25, 2.55);
const ORIGIN = new THREE.Vector3(0, 0, 0);

// Hoisted scratch math objects (zero per-frame GC allocations)
const _upRadial = new THREE.Vector3();
const _forward = new THREE.Vector3();
const _right = new THREE.Vector3();
const _orthoForward = new THREE.Vector3();
const _basis = new THREE.Matrix4();
const _worldUp = new THREE.Vector3(0, 1, 0);
const _worldX = new THREE.Vector3(1, 0, 0);
const _fpNadir = new THREE.Vector3();
const _fpU = new THREE.Vector3();
const _fpV = new THREE.Vector3();
const _fpDir = new THREE.Vector3();

const FOOTPRINT_SEGMENTS = 72;
const FOOTPRINT_RINGS = 12;
const FOOTPRINT_CAP_TRIS = FOOTPRINT_SEGMENTS * (1 + (FOOTPRINT_RINGS - 1) * 2);

/** Approximate sub-solar direction in ECEF-aligned Three.js coordinates (+Y = North). */
function computeSunDirection(date: Date, frame: OrbitFrame, gmst: number): THREE.Vector3 {
  const startOfYear = Date.UTC(date.getUTCFullYear(), 0, 1);
  const dayOfYear = (date.getTime() - startOfYear) / 86_400_000;
  const declRad = THREE.MathUtils.degToRad(
    -23.44 * Math.cos(((2 * Math.PI) / 365) * (dayOfYear + 10)),
  );
  const utcHours =
    date.getUTCHours() + date.getUTCMinutes() / 60 + date.getUTCSeconds() / 3600;
  const subSolarLonRad = THREE.MathUtils.degToRad((12 - utcHours) * 15);

  const cosD = Math.cos(declRad);
  const x = cosD * Math.cos(subSolarLonRad);
  const y = Math.sin(declRad);
  const z = -cosD * Math.sin(subSolarLonRad);
  const vec = new THREE.Vector3(x, y, z).normalize();
  if (frame === "eci") {
    vec.applyAxisAngle(_worldUp, gmst);
  }
  return vec;
}

/** Orient a 3D spacecraft model along its nadir (-radial) and velocity tangent vectors. */
function orientSpacecraft(
  mesh: THREE.Group,
  pos: THREE.Vector3,
  nextPos: THREE.Vector3 | null,
  camera: THREE.Camera,
): void {
  mesh.position.copy(pos);
  _upRadial.copy(pos).normalize();
  if (nextPos) {
    _forward.copy(nextPos).sub(pos).normalize();
  } else {
    _forward.crossVectors(_worldUp, _upRadial).normalize();
  }

  if (_forward.lengthSq() > 0.001) {
    _right.crossVectors(_upRadial, _forward).normalize();
    _orthoForward.crossVectors(_right, _upRadial).normalize();
    _basis.makeBasis(_right, _upRadial, _orthoForward);
    mesh.quaternion.setFromRotationMatrix(_basis);
  }

  const camDist = camera.position.distanceTo(pos);
  const scale = THREE.MathUtils.clamp(camDist * 0.017, 0.012, 0.062);
  mesh.scale.setScalar(scale);

  let beacon = mesh.userData.beaconRing as THREE.Object3D | undefined;
  if (!beacon) {
    beacon = mesh.getObjectByName("beaconRing") ?? undefined;
    mesh.userData.beaconRing = beacon;
  }
  if (beacon) {
    beacon.lookAt(camera.position);
  }
}

export function OrbitalGlobe({
  objects,
  visibleIds,
  simTimeRef,
  frame,
  followFocus,
  selectedId,
  selectedConjunction,
  oemOverlay = null,
  groundStation = null,
  pickingGroundStation = false,
  flyNonce,
  resetViewNonce,
  paused = false,
  onSelectObject,
  onHoverObject,
  onPickGroundStation,
  onTelemetryUpdate,
  onOemDivergenceUpdate,
}: OrbitalGlobeProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const selectedIdRef = useRef<string | null>(selectedId);
  const selectedConjRef = useRef<ConjunctionCandidate | null>(selectedConjunction);
  const oemOverlayRef = useRef<OemOverlayState | null>(oemOverlay);
  const groundStationRef = useRef<GroundStation | null>(groundStation);
  const pickingGroundRef = useRef<boolean>(pickingGroundStation);
  const visibleIdsRef = useRef<Set<string> | null>(visibleIds);
  const frameRef = useRef<OrbitFrame>(frame);
  const followRef = useRef<boolean>(followFocus);
  const flyNonceRef = useRef<number>(flyNonce);
  const resetNonceRef = useRef<number>(resetViewNonce);
  const pausedRef = useRef<boolean>(paused);
  const onSelectRef = useRef(onSelectObject);
  const onHoverRef = useRef(onHoverObject);
  const onPickGroundRef = useRef(onPickGroundStation);
  const onTelemetryRef = useRef(onTelemetryUpdate);
  const onOemDivRef = useRef(onOemDivergenceUpdate);
  const colorDirtyRef = useRef(true);

  if (
    selectedIdRef.current !== selectedId ||
    selectedConjRef.current !== selectedConjunction ||
    visibleIdsRef.current !== visibleIds
  ) {
    colorDirtyRef.current = true;
  }

  selectedIdRef.current = selectedId;
  selectedConjRef.current = selectedConjunction;
  oemOverlayRef.current = oemOverlay;
  groundStationRef.current = groundStation;
  pickingGroundRef.current = pickingGroundStation;
  visibleIdsRef.current = visibleIds;
  frameRef.current = frame;
  followRef.current = followFocus;
  flyNonceRef.current = flyNonce;
  resetNonceRef.current = resetViewNonce;
  pausedRef.current = paused;
  onSelectRef.current = onSelectObject;
  onHoverRef.current = onHoverObject;
  onPickGroundRef.current = onPickGroundStation;
  onTelemetryRef.current = onTelemetryUpdate;
  onOemDivRef.current = onOemDivergenceUpdate;

  const sats = useMemo<FleetSatMeta[]>(() => {
    const list: FleetSatMeta[] = [];
    for (let i = 0; i < objects.length; i++) {
      const obj = objects[i];
      list.push({ obj, kind: classifyObject(obj), globalIdx: i });
    }
    return list;
  }, [objects]);

  const satsRef = useRef<FleetSatMeta[]>(sats);
  satsRef.current = sats;
  const syncFleetRef = useRef<((nextSats: FleetSatMeta[]) => void) | null>(null);

  useEffect(() => {
    syncFleetRef.current?.(sats);
  }, [sats]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    colorDirtyRef.current = true;

    // Lazy main-thread SatRec cache (only initializes the 1-2 focused/hovered objects, never all 12k)
    const satrecCache = new Map<string, satellite.SatRec | null>();
    const getSatrec = (sat: FleetSatMeta): satellite.SatRec | null => {
      const id = sat.obj.NORAD_CAT_ID_STR;
      if (satrecCache.has(id)) {
        return satrecCache.get(id) ?? null;
      }
      const sr = initSatrec(sat.obj);
      satrecCache.set(id, sr);
      return sr;
    };

    let currentSats: FleetSatMeta[] = [];
    const satById = new Map<string, FleetSatMeta>();

    // Shared singleton SGP4 Web Worker (zero-allocation ping-pong Float32Array + SoA transfer)
    let workerReady = false;
    let workerBusy = false;
    let recycleBuffer: ArrayBuffer | null = null;
    let lastWorkerDispatchMs = 0;
    let workerMaskDirty = true;
    let activeVisibleCount = 0;
    const worker: Worker | null = getSharedSgp4Worker();

    THREE.ColorManagement.enabled = true;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#080d17");

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    const camera = new THREE.PerspectiveCamera(39, width / height, 0.01, 260);
    const initGmst = computeGmst(simTimeRef.current);
    const initSunDir = computeSunDirection(simTimeRef.current, frameRef.current, initGmst);
    const initCamDir = initSunDir
      .clone()
      .applyAxisAngle(_worldUp, THREE.MathUtils.degToRad(-42))
      .add(new THREE.Vector3(0, 0.24, 0))
      .normalize();
    camera.position.copy(initCamDir.multiplyScalar(3.55));

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: "high-performance",
    });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.28;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    container.appendChild(renderer.domElement);

    const handleContextLost = (e: Event) => {
      e.preventDefault();
    };
    renderer.domElement.addEventListener("webglcontextlost", handleContextLost, false);

    const prefersReducedMotion =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !prefersReducedMotion;
    controls.dampingFactor = 0.06;
    controls.minDistance = 0.14;
    controls.maxDistance = 42;
    controls.enablePan = false;

    const celestialGroup = new THREE.Group();
    scene.add(celestialGroup);

    // One-time baked deep-space Milky Way skydome (zero per-frame FBM fragment cost)
    const skyGeo = new THREE.SphereGeometry(95, 36, 24);
    const skyTex = createBakedSkydomeTexture();
    const skyMat = new THREE.MeshBasicMaterial({
      map: skyTex,
      side: THREE.BackSide,
      depthWrite: false,
    });
    celestialGroup.add(new THREE.Mesh(skyGeo, skyMat));

    // Multi-magnitude spectral starfield with incandescent cores & 4-point diffraction spikes
    const starCount = 3400;
    const starPositions = new Float32Array(starCount * 3);
    const starColors = new Float32Array(starCount * 3);
    const starSizes = new Float32Array(starCount);
    const starSpark = new Float32Array(starCount);
    const spectralPalette = [
      new THREE.Color("#cfe4ff"),
      new THREE.Color("#edf5ff"),
      new THREE.Color("#fffcf5"),
      new THREE.Color("#ffe7c2"),
      new THREE.Color("#ffd4ad"),
    ];
    for (let i = 0; i < starCount; i++) {
      const r = 48 + Math.random() * 38;
      let x = 0;
      let y = 0;
      let z = 0;
      if (i < starCount * 0.4) {
        const angle = Math.random() * Math.PI * 2;
        const spread = (Math.random() - 0.5) * 0.48;
        const v = new THREE.Vector3(Math.cos(angle), spread, Math.sin(angle))
          .normalize()
          .applyAxisAngle(new THREE.Vector3(1, 0, 0.4).normalize(), 1.05);
        x = v.x * r;
        y = v.y * r;
        z = v.z * r;
      } else {
        const theta = Math.random() * Math.PI * 2;
        const phi = Math.acos(2 * Math.random() - 1);
        x = r * Math.sin(phi) * Math.cos(theta);
        y = r * Math.cos(phi);
        z = r * Math.sin(phi) * Math.sin(theta);
      }
      starPositions[i * 3] = x;
      starPositions[i * 3 + 1] = y;
      starPositions[i * 3 + 2] = z;

      const mag = Math.pow(Math.random(), 3.6);
      const tint = spectralPalette[Math.floor(Math.random() * spectralPalette.length)];
      const brightness = 0.42 + mag * 0.85;
      starColors[i * 3] = tint.r * brightness;
      starColors[i * 3 + 1] = tint.g * brightness;
      starColors[i * 3 + 2] = tint.b * brightness;
      starSizes[i] = 1.0 + mag * 5.2;
      starSpark[i] = mag > 0.55 ? (mag - 0.55) / 0.45 : 0.0;
    }
    const starGeo = new THREE.BufferGeometry();
    starGeo.setAttribute("position", new THREE.BufferAttribute(starPositions, 3));
    starGeo.setAttribute("color", new THREE.BufferAttribute(starColors, 3));
    starGeo.setAttribute("aSize", new THREE.BufferAttribute(starSizes, 1));
    starGeo.setAttribute("aSpark", new THREE.BufferAttribute(starSpark, 1));
    const starMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      vertexColors: true,
      vertexShader: `
        attribute float aSize;
        attribute float aSpark;
        varying vec3 vColor;
        varying float vSpark;
        void main() {
          vColor = color;
          vSpark = aSpark;
          vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
          gl_PointSize = clamp(aSize * (220.0 / max(-mvPosition.z, 1.0)), 1.5, 22.0);
          gl_Position = projectionMatrix * mvPosition;
        }
      `,
      fragmentShader: `
        varying vec3 vColor;
        varying float vSpark;
        void main() {
          vec2 uv = gl_PointCoord - vec2(0.5);
          float d = length(uv);
          if (d > 0.5) discard;
          float core = exp(-d * d * 78.0);
          float halo = exp(-d * 9.5) * 0.38;
          float spikeX = exp(-abs(uv.y) * 44.0) * exp(-abs(uv.x) * 6.5);
          float spikeY = exp(-abs(uv.x) * 44.0) * exp(-abs(uv.y) * 6.5);
          float spikes = (spikeX + spikeY) * 0.65 * vSpark;
          float intensity = core + halo + spikes;
          if (intensity < 0.015) discard;
          vec3 finalCol = mix(vColor, vec3(1.0, 1.0, 1.0), clamp(core * 0.85, 0.0, 1.0));
          gl_FragColor = vec4(finalCol * intensity, clamp(intensity, 0.0, 1.0));
        }
      `,
    });
    celestialGroup.add(new THREE.Points(starGeo, starMat));

    // Balanced day/night terminator lighting
    const hemiLight = new THREE.HemisphereLight("#6b93c2", "#17263d", 0.52);
    scene.add(hemiLight);

    const sun = new THREE.DirectionalLight("#fffaf0", 2.95);
    sun.position.copy(initSunDir.clone().multiplyScalar(12));
    scene.add(sun);

    const nightFill = new THREE.DirectionalLight("#567fb3", 0.28);
    nightFill.position.copy(initSunDir.clone().multiplyScalar(-10));
    scene.add(nightFill);

    // Earth + Clouds group (rotates in ECI mode, fixed in ECEF mode)
    const earthGroup = new THREE.Group();
    earthGroup.rotation.y = Math.PI;
    scene.add(earthGroup);

    const loader = new THREE.TextureLoader();
    const dayTex = loader.load("./textures/earth_day.webp");
    dayTex.colorSpace = THREE.SRGBColorSpace;
    dayTex.anisotropy = 8;

    const normalTex = loader.load("./textures/earth_normal.webp");
    const nightTex = loader.load("./textures/earth_night.webp");
    nightTex.anisotropy = 8;
    const cloudsTex = loader.load("./textures/earth_clouds.webp");
    cloudsTex.colorSpace = THREE.SRGBColorSpace;

    const earthGeo = new THREE.SphereGeometry(1, 72, 54);
    const earthMat = new THREE.MeshStandardMaterial({
      map: dayTex,
      normalMap: normalTex,
      normalScale: new THREE.Vector2(0.55, 0.55),
      roughness: 0.94,
      metalness: 0.0,
    });
    const earthMesh = new THREE.Mesh(earthGeo, earthMat);
    earthGroup.add(earthMesh);

    // NASA Black Marble city lights blended smoothly across the solar terminator
    const nightGeo = new THREE.SphereGeometry(1.0012, 72, 54);
    const nightMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: {
        uNightMap: { value: nightTex },
        uSunDir: { value: initSunDir.clone() },
      },
      vertexShader: `
        varying vec2 vUv;
        varying vec3 vWorldNormal;
        void main() {
          vUv = uv;
          vWorldNormal = normalize(mat3(modelMatrix) * normal);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        uniform sampler2D uNightMap;
        uniform vec3 uSunDir;
        varying vec2 vUv;
        varying vec3 vWorldNormal;

        void main() {
          float sunDot = dot(normalize(vWorldNormal), normalize(uSunDir));
          float nightMask = smoothstep(0.12, -0.24, sunDot);
          if (nightMask <= 0.001) discard;

          vec3 raw = texture2D(uNightMap, vUv).rgb;
          vec3 lights = max(raw - vec3(0.085, 0.085, 0.145), 0.0);
          vec3 warmLights = pow(lights, vec3(1.12)) * vec3(1.55, 1.22, 0.80);
          gl_FragColor = vec4(warmLights * nightMask, 1.0);
        }
      `,
    });
    earthGroup.add(new THREE.Mesh(nightGeo, nightMat));

    const cloudsGeo = new THREE.SphereGeometry(1.007, 64, 48);
    const cloudsMat = new THREE.MeshPhongMaterial({
      map: cloudsTex,
      color: new THREE.Color("#ffffff"),
      transparent: true,
      opacity: 0.52,
      depthWrite: false,
    });
    earthGroup.add(new THREE.Mesh(cloudsGeo, cloudsMat));

    // Two-layer Rayleigh atmospheric horizon
    const innerAtmoGeo = new THREE.SphereGeometry(1.012, 64, 48);
    const innerAtmoMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.FrontSide,
      vertexShader: `
        varying vec3 vNormal;
        void main() {
          vNormal = normalize(normalMatrix * normal);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        varying vec3 vNormal;
        void main() {
          float rim = 1.0 - max(dot(vNormal, vec3(0.0, 0.0, 1.0)), 0.0);
          float intensity = pow(rim, 3.6) * 0.62;
          gl_FragColor = vec4(0.36, 0.68, 1.0, 1.0) * intensity;
        }
      `,
    });
    scene.add(new THREE.Mesh(innerAtmoGeo, innerAtmoMat));

    const atmoGeo = new THREE.SphereGeometry(1.045, 64, 48);
    const atmoMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.BackSide,
      vertexShader: `
        varying vec3 vNormal;
        void main() {
          vNormal = normalize(normalMatrix * normal);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        varying vec3 vNormal;
        void main() {
          float intensity = pow(0.68 - dot(vNormal, vec3(0.0, 0.0, 1.0)), 3.0);
          gl_FragColor = vec4(0.32, 0.66, 1.0, 1.0) * intensity * 1.15;
        }
      `,
    });
    scene.add(new THREE.Mesh(atmoGeo, atmoMat));

    // Typed fleet reticle layers + O(1) GPU Color-ID Picking FBO scene
    interface FleetLayer {
      kind: ObjectClass;
      list: FleetSatMeta[];
      positions: Float32Array;
      colors: Float32Array;
      geo: THREE.BufferGeometry;
      mat: THREE.PointsMaterial;
      tex: THREE.CanvasTexture;
      points: THREE.Points;
      pickGeo: THREE.BufferGeometry;
      pickMat: THREE.ShaderMaterial;
      pickPoints: THREE.Points;
    }

    const PICK_PATCH = 9;
    const pickingScene = new THREE.Scene();
    pickingScene.background = new THREE.Color(0x000000);
    const pickingTarget = new THREE.WebGLRenderTarget(PICK_PATCH, PICK_PATCH, {
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      type: THREE.UnsignedByteType,
      depthBuffer: true,
    });
    const pickPixelBuffer = new Uint8Array(PICK_PATCH * PICK_PATCH * 4);
    const pickEarthGeo = new THREE.SphereGeometry(0.996, 36, 24);
    const pickEarthMat = new THREE.MeshBasicMaterial({ color: 0x000000 });
    pickingScene.add(new THREE.Mesh(pickEarthGeo, pickEarthMat));

    let fleetLayers: FleetLayer[] = [];

    const applyFleet = (nextSats: FleetSatMeta[]) => {
      for (const layer of fleetLayers) {
        scene.remove(layer.points);
        pickingScene.remove(layer.pickPoints);
        layer.geo.dispose();
        layer.mat.dispose();
        layer.tex.dispose();
        layer.pickGeo.dispose();
        layer.pickMat.dispose();
      }
      currentSats = nextSats;
      satById.clear();
      const byClass: Record<ObjectClass, FleetSatMeta[]> = {
        payload: [],
        debris: [],
        station: [],
      };
      for (const s of currentSats) {
        satById.set(s.obj.NORAD_CAT_ID_STR, s);
        byClass[s.kind].push(s);
      }

      const denseFleet = currentSats.length > 1500;
      fleetLayers = (["payload", "debris", "station"] as const).map((kind) => {
        const list = byClass[kind];
        const count = Math.max(list.length, 1);
        const positions = new Float32Array(count * 3);
        positions.fill(1e6);
        const colors = new Float32Array(count * 3);
        const posAttr = new THREE.BufferAttribute(positions, 3);
        const geo = new THREE.BufferGeometry();
        geo.setAttribute("position", posAttr);
        geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
        geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 100);
        const tex = createMarkerTexture(kind);
        const mat = new THREE.PointsMaterial({
          map: tex,
          vertexColors: true,
          size:
            kind === "station"
              ? 0.092
              : kind === "payload"
                ? denseFleet
                  ? 0.052
                  : 0.068
                : denseFleet
                  ? 0.046
                  : 0.058,
          sizeAttenuation: true,
          transparent: true,
          alphaTest: 0.12,
          depthWrite: false,
        });
        const points = new THREE.Points(geo, mat);
        points.frustumCulled = false;
        scene.add(points);

        // Share the exact same position BufferAttribute for O(1) GPU Color-ID picking
        const pickIds = new Float32Array(count * 3);
        for (let i = 0; i < list.length; i++) {
          const [r, g, b] = encodePickIdRgb(list[i].globalIdx);
          pickIds[i * 3] = r;
          pickIds[i * 3 + 1] = g;
          pickIds[i * 3 + 2] = b;
        }
        const pickGeo = new THREE.BufferGeometry();
        pickGeo.setAttribute("position", posAttr);
        pickGeo.setAttribute("aPickId", new THREE.BufferAttribute(pickIds, 3));
        pickGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 100);
        const pickMat = new THREE.ShaderMaterial({
          vertexShader: `
            attribute vec3 aPickId;
            varying vec3 vPickId;
            void main() {
              vPickId = aPickId;
              vec4 mv = modelViewMatrix * vec4(position, 1.0);
              gl_Position = projectionMatrix * mv;
              gl_PointSize = position.x > 1e5 ? 0.0 : ${kind === "station" ? "11.0" : "8.0"};
            }
          `,
          fragmentShader: `
            varying vec3 vPickId;
            void main() {
              if (length(gl_PointCoord - vec2(0.5)) > 0.5) discard;
              gl_FragColor = vec4(vPickId, 1.0);
            }
          `,
        });
        const pickPoints = new THREE.Points(pickGeo, pickMat);
        pickPoints.frustumCulled = false;
        pickingScene.add(pickPoints);

        return {
          kind,
          list,
          positions,
          colors,
          geo,
          mat,
          tex,
          points,
          pickGeo,
          pickMat,
          pickPoints,
        };
      });

      activeVisibleCount = currentSats.length;
      recycleBuffer = null;
      workerReady = false;
      workerBusy = false;
      workerMaskDirty = true;
      colorDirtyRef.current = true;
      if (worker && currentSats.length > 0) {
        const soa = packObjectsToSoA(currentSats.map((s) => s.obj));
        worker.postMessage({ type: "init_soa", soa }, getSoATransferables(soa));
      }
    };

    let lastOrbitKeyA = "";
    let lastOrbitKeyB = "";

    const unsubscribeWorker = subscribeSgp4Worker((data) => {
      if (data.type === "ready") {
        workerReady = true;
        workerMaskDirty = true;
      } else if (data.type === "positions") {
        workerBusy = false;
        const buf = data.buffer as ArrayBuffer;
        const flat = new Float32Array(buf);
        if (flat.length < currentSats.length * 3) {
          return;
        }
        for (const layer of fleetLayers) {
          for (let i = 0; i < layer.list.length; i++) {
            const gIdx = layer.list[i].globalIdx * 3;
            layer.positions[i * 3] = flat[gIdx];
            layer.positions[i * 3 + 1] = flat[gIdx + 1];
            layer.positions[i * 3 + 2] = flat[gIdx + 2];
          }
          if (layer.list.length > 0) {
            (layer.geo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
          }
        }
        recycleBuffer = buf;
      } else if (data.type === "orbit_track_result") {
        const pts = new Float32Array(data.buffer as ArrayBuffer);
        if (data.slot === "A" && data.requestKey === lastOrbitKeyA) {
          orbitGeoA.setAttribute("position", new THREE.BufferAttribute(pts, 3));
          orbitGeoA.computeBoundingSphere();
          orbitLineA.visible = pts.length > 0;
        } else if (data.slot === "B" && data.requestKey === lastOrbitKeyB) {
          orbitGeoB.setAttribute("position", new THREE.BufferAttribute(pts, 3));
          orbitGeoB.computeBoundingSphere();
          orbitLineB.visible = pts.length > 0;
        }
      }
    });

    applyFleet(satsRef.current);
    syncFleetRef.current = applyFleet;

    // Dynamic 3D miniature spacecraft models for focused object(s)
    let focusMeshA: THREE.Group | null = null;
    let focusMeshAKind = "";
    let focusMeshB: THREE.Group | null = null;
    let focusMeshBKind = "";

    const ensureFocusModel = (
      slot: "A" | "B",
      sat: FleetSatMeta | null,
      beaconHex: string,
    ): THREE.Group | null => {
      const targetKey = sat ? `${sat.kind}:${beaconHex}` : "";
      if (slot === "A") {
        if (focusMeshAKind !== targetKey) {
          if (focusMeshA) {
            scene.remove(focusMeshA);
            disposeGroup(focusMeshA);
            focusMeshA = null;
          }
          focusMeshAKind = targetKey;
          if (sat) {
            focusMeshA = createSpacecraftModel(sat.kind, beaconHex);
            scene.add(focusMeshA);
          }
        }
        return focusMeshA;
      }
      if (focusMeshBKind !== targetKey) {
        if (focusMeshB) {
          scene.remove(focusMeshB);
          disposeGroup(focusMeshB);
          focusMeshB = null;
        }
        focusMeshBKind = targetKey;
        if (sat) {
          focusMeshB = createSpacecraftModel(sat.kind, beaconHex);
          scene.add(focusMeshB);
        }
      }
      return focusMeshB;
    };

    // Orbit tracks
    const orbitGeoA = new THREE.BufferGeometry();
    const orbitMatA = new THREE.LineBasicMaterial({
      color: "#38bdf8",
      transparent: true,
      opacity: 0.9,
    });
    const orbitLineA = new THREE.Line(orbitGeoA, orbitMatA);
    orbitLineA.visible = false;
    scene.add(orbitLineA);

    const orbitGeoB = new THREE.BufferGeometry();
    const orbitMatB = new THREE.LineBasicMaterial({
      color: "#f59e0b",
      transparent: true,
      opacity: 0.9,
    });
    const orbitLineB = new THREE.Line(orbitGeoB, orbitMatB);
    orbitLineB.visible = false;
    scene.add(orbitLineB);

    // Conjunction pair separation connector line
    const sepGeo = new THREE.BufferGeometry();
    sepGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3));
    const sepMat = new THREE.LineBasicMaterial({
      color: "#fb7185",
      transparent: true,
      opacity: 0.85,
    });
    const sepLine = new THREE.Line(sepGeo, sepMat);
    sepLine.visible = false;
    scene.add(sepLine);

    // Selected satellite nadir drop-line & sub-satellite surface dot
    const nadirGeo = new THREE.BufferGeometry();
    nadirGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3));
    const nadirMat = new THREE.LineBasicMaterial({
      color: "#38bdf8",
      transparent: true,
      opacity: 0.55,
    });
    const nadirLine = new THREE.Line(nadirGeo, nadirMat);
    nadirLine.visible = false;
    scene.add(nadirLine);

    const subSatGeo = new THREE.SphereGeometry(0.011, 12, 12);
    const subSatMat = new THREE.MeshBasicMaterial({ color: "#38bdf8" });
    const subSatMarker = new THREE.Mesh(subSatGeo, subSatMat);
    subSatMarker.visible = false;
    scene.add(subSatMarker);

    // Earth-fixed surface overlay group (rotates with GMST in ECI mode so ECEF tracks stay locked to continents)
    const surfaceOverlayGroup = new THREE.Group();
    scene.add(surfaceOverlayGroup);

    // 1-orbit ECEF ground track projected onto Earth's surface (r = 1.003)
    const groundTrackGeo = new THREE.BufferGeometry();
    const groundTrackMat = new THREE.LineDashedMaterial({
      color: "#22d3ee",
      transparent: true,
      opacity: 0.65,
      dashSize: 0.022,
      gapSize: 0.012,
    });
    const groundTrackLine = new THREE.Line(groundTrackGeo, groundTrackMat);
    groundTrackLine.visible = false;
    surfaceOverlayGroup.add(groundTrackLine);

    // Ground station pin & surface ring (locked to Earth continents in ECEF and ECI)
    const stationPinGeo = new THREE.SphereGeometry(0.013, 14, 14);
    const stationPinMat = new THREE.MeshBasicMaterial({ color: "#34d399" });
    const stationPinMesh = new THREE.Mesh(stationPinGeo, stationPinMat);
    stationPinMesh.visible = false;
    surfaceOverlayGroup.add(stationPinMesh);

    const stationRingGeo = new THREE.RingGeometry(0.02, 0.028, 32);
    const stationRingMat = new THREE.MeshBasicMaterial({
      color: "#34d399",
      transparent: true,
      opacity: 0.85,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const stationRingMesh = new THREE.Mesh(stationRingGeo, stationRingMat);
    stationRingMesh.visible = false;
    surfaceOverlayGroup.add(stationRingMesh);

    // Live ground-station-to-spacecraft line-of-sight beam
    const losGeo = new THREE.BufferGeometry();
    losGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3));
    const losMat = new THREE.LineBasicMaterial({
      color: "#34d399",
      transparent: true,
      opacity: 0.9,
    });
    const losLine = new THREE.Line(losGeo, losMat);
    losLine.visible = false;
    losLine.frustumCulled = false;
    scene.add(losLine);

    // Live horizon visibility footprint ring, translucent surface cap, and subtle coverage cone
    const footprintRingGeo = new THREE.BufferGeometry();
    footprintRingGeo.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(FOOTPRINT_SEGMENTS * 3), 3),
    );
    const footprintRingMat = new THREE.LineBasicMaterial({
      color: "#38bdf8",
      transparent: true,
      opacity: 0.85,
    });
    const footprintRingLine = new THREE.LineLoop(footprintRingGeo, footprintRingMat);
    footprintRingLine.visible = false;
    footprintRingLine.frustumCulled = false;
    scene.add(footprintRingLine);

    const footprintCapGeo = new THREE.BufferGeometry();
    footprintCapGeo.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(FOOTPRINT_CAP_TRIS * 3 * 3), 3),
    );
    const footprintCapMat = new THREE.MeshBasicMaterial({
      color: "#38bdf8",
      transparent: true,
      opacity: 0.11,
      depthWrite: false,
      side: THREE.FrontSide,
    });
    const footprintCapMesh = new THREE.Mesh(footprintCapGeo, footprintCapMat);
    footprintCapMesh.visible = false;
    footprintCapMesh.frustumCulled = false;
    scene.add(footprintCapMesh);

    const coverageConeGeo = new THREE.BufferGeometry();
    coverageConeGeo.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(FOOTPRINT_SEGMENTS * 3 * 3), 3),
    );
    const coverageConeMat = new THREE.MeshBasicMaterial({
      color: "#38bdf8",
      transparent: true,
      opacity: 0.055,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const coverageConeMesh = new THREE.Mesh(coverageConeGeo, coverageConeMat);
    coverageConeMesh.visible = false;
    coverageConeMesh.frustumCulled = false;
    scene.add(coverageConeMesh);

    // TCA encounter marker
    const tcaGeo = new THREE.SphereGeometry(0.016, 14, 14);
    const tcaMat = new THREE.MeshBasicMaterial({
      color: "#fb7185",
      transparent: true,
      opacity: 0.95,
    });
    const tcaMarker = new THREE.Mesh(tcaGeo, tcaMat);
    tcaMarker.visible = false;
    scene.add(tcaMarker);

    // SGP4 GP vs. Special Perturbations OEM divergence overlay
    const oemTrackGeo = new THREE.BufferGeometry();
    const oemTrackMat = new THREE.LineBasicMaterial({
      color: "#c084fc",
      transparent: true,
      opacity: 0.88,
    });
    const oemTrackLine = new THREE.Line(oemTrackGeo, oemTrackMat);
    oemTrackLine.visible = false;
    scene.add(oemTrackLine);

    const oemMarkerGeo = new THREE.OctahedronGeometry(0.015, 0);
    const oemMarkerMat = new THREE.MeshBasicMaterial({ color: "#e879f9" });
    const oemMarker = new THREE.Mesh(oemMarkerGeo, oemMarkerMat);
    oemMarker.visible = false;
    scene.add(oemMarker);

    const oemDivGeo = new THREE.BufferGeometry();
    oemDivGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3));
    const oemDivMat = new THREE.LineBasicMaterial({
      color: "#f43f5e",
      transparent: true,
      opacity: 0.95,
    });
    const oemDivLine = new THREE.Line(oemDivGeo, oemDivMat);
    oemDivLine.visible = false;
    scene.add(oemDivLine);

    let flyDesiredCamPos: THREE.Vector3 | null = null;
    let lastHandledFlyNonce = flyNonceRef.current;
    let lastHandledResetNonce = resetNonceRef.current;

    const raycaster = new THREE.Raycaster();
    raycaster.params.Points = { threshold: 0.04 };
    const pointer = new THREE.Vector2();
    let pointerDownPos = { x: 0, y: 0 };
    let lastHoverCheck = 0;

    const pickFleetAtClient = (
      clientX: number,
      clientY: number,
    ): { sat: FleetSatMeta; rect: DOMRect } | null => {
      if (currentSats.length === 0) return null;
      const rect = renderer.domElement.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;

      // O(1) GPU Color-ID Picking FBO: render a 9x9 patch around cursor in <0.3ms at 50k objects
      const px = Math.floor(clientX - rect.left);
      const py = Math.floor(clientY - rect.top);
      const half = Math.floor(PICK_PATCH / 2);
      const prevTarget = renderer.getRenderTarget();
      camera.setViewOffset(rect.width, rect.height, px - half, py - half, PICK_PATCH, PICK_PATCH);
      renderer.setRenderTarget(pickingTarget);
      renderer.clear();
      renderer.render(pickingScene, camera);
      renderer.readRenderTargetPixels(pickingTarget, 0, 0, PICK_PATCH, PICK_PATCH, pickPixelBuffer);
      renderer.setRenderTarget(prevTarget);
      camera.clearViewOffset();

      const pickedGlobalIdx = findNearestPickIdInPatch(pickPixelBuffer, PICK_PATCH);
      if (pickedGlobalIdx >= 0 && pickedGlobalIdx < currentSats.length) {
        return { sat: currentSats[pickedGlobalIdx], rect };
      }
      return null;
    };

    const handlePointerDown = (e: PointerEvent) => {
      pointerDownPos = { x: e.clientX, y: e.clientY };
      flyDesiredCamPos = null;
    };

    const handlePointerMove = (e: PointerEvent) => {
      const now = performance.now();
      if (now - lastHoverCheck < 45) return;
      lastHoverCheck = now;

      const hit = pickFleetAtClient(e.clientX, e.clientY);
      if (hit) {
        container.dataset.hover = "true";
        const hoverSr = getSatrec(hit.sat);
        const live = hoverSr
          ? propagateScenePosition(hoverSr, simTimeRef.current, undefined, frameRef.current)
          : null;
        onHoverRef.current?.({
          obj: hit.sat.obj,
          altitudeKm: live ? live.altitudeKm : hit.sat.obj.PERIGEE_KM,
          screenX: e.clientX - hit.rect.left,
          screenY: e.clientY - hit.rect.top,
        });
      } else {
        delete container.dataset.hover;
        onHoverRef.current?.(null);
      }
    };

    const handlePointerLeave = () => {
      delete container.dataset.hover;
      onHoverRef.current?.(null);
    };

    const handlePointerUp = (e: PointerEvent) => {
      const moved = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
      if (moved > 5) return;

      if (pickingGroundRef.current && onPickGroundRef.current) {
        const rect = renderer.domElement.getBoundingClientRect();
        pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
        pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
        raycaster.setFromCamera(pointer, camera);
        const hits = raycaster.intersectObject(earthMesh, false);
        if (hits.length > 0) {
          const hitPt = hits[0].point.clone();
          if (frameRef.current === "eci") {
            const g = computeGmst(simTimeRef.current);
            hitPt.applyAxisAngle(_worldUp, -g);
          }
          const { latDeg, lonDeg } = sceneEcefToLatLon(hitPt.x, hitPt.y, hitPt.z);
          onPickGroundRef.current(latDeg, lonDeg);
          return;
        }
      }

      if (currentSats.length === 0) return;

      const hit = pickFleetAtClient(e.clientX, e.clientY);
      if (hit) {
        onSelectRef.current(hit.sat.obj);
      } else if (selectedIdRef.current !== null || selectedConjRef.current !== null) {
        onSelectRef.current(null);
      }
    };

    renderer.domElement.addEventListener("pointerdown", handlePointerDown);
    renderer.domElement.addEventListener("pointermove", handlePointerMove);
    renderer.domElement.addEventListener("pointerleave", handlePointerLeave);
    renderer.domElement.addEventListener("pointerup", handlePointerUp);

    const resizeObserver = new ResizeObserver(() => {
      const w = container.clientWidth || window.innerWidth;
      const h = container.clientHeight || window.innerHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    let lastGroundTrackKey = "";
    let lastOemTrackKey = "";
    let lastTcaKey = "";
    let lastTelemetryPush = 0;
    let lastSunKey = "";
    let rafId = 0;

    const posVecA = new THREE.Vector3();
    const nextVecA = new THREE.Vector3();
    const posVecB = new THREE.Vector3();
    const nextVecB = new THREE.Vector3();
    const nadirSurface = new THREE.Vector3();
    const desiredTarget = new THREE.Vector3();
    const stationWorldPos = new THREE.Vector3();
    const stationNormal = new THREE.Vector3();
    const losDelta = new THREE.Vector3();
    let lastStationKey = "";

    const animate = (nowMs: number) => {
      rafId = window.requestAnimationFrame(animate);
      if (pausedRef.current) return;
      const simDate = simTimeRef.current;
      const curFrame = frameRef.current;
      const gmst = computeGmst(simDate);

      if (curFrame === "eci") {
        earthGroup.rotation.y = Math.PI + gmst;
        surfaceOverlayGroup.rotation.y = gmst;
        celestialGroup.rotation.y = 0;
      } else {
        earthGroup.rotation.y = Math.PI;
        surfaceOverlayGroup.rotation.y = 0;
        celestialGroup.rotation.y = -gmst;
      }

      const sunBucket = Math.floor(simDate.getTime() / 60_000);
      const sunKey = `${sunBucket}:${curFrame}`;
      if (sunKey !== lastSunKey) {
        lastSunKey = sunKey;
        const sunDir = computeSunDirection(simDate, curFrame, gmst);
        sun.position.copy(sunDir.clone().multiplyScalar(12));
        nightFill.position.copy(sunDir.clone().multiplyScalar(-10));
        nightMat.uniforms.uSunDir.value.copy(sunDir);
      }

      const activeConj = selectedConjRef.current;
      const activeId = selectedIdRef.current;
      const filterSet = visibleIdsRef.current;
      const conjId1 = activeConj?.OBJECT1.OBJECT_DESIGNATOR ?? null;
      const conjId2 = activeConj?.OBJECT2.OBJECT_DESIGNATOR ?? null;

      // Update vertex colors & worker visibility mask ONLY when filter or selection changes
      if (colorDirtyRef.current) {
        colorDirtyRef.current = false;
        workerMaskDirty = true;
        for (const layer of fleetLayers) {
          const defaultColor =
            layer.kind === "station"
              ? COLOR_STATION
              : layer.kind === "debris"
                ? COLOR_DEBRIS
                : COLOR_PAYLOAD;

          for (let i = 0; i < layer.list.length; i++) {
            const sat = layer.list[i];
            const nid = sat.obj.NORAD_CAT_ID_STR;
            const isVisible = filterSet === null || filterSet.has(nid);
            const col = !isVisible
              ? COLOR_DIM
              : sat.obj.STALE_WARNING
                ? COLOR_STALE
                : defaultColor;
            layer.colors[i * 3] = col.r;
            layer.colors[i * 3 + 1] = col.g;
            layer.colors[i * 3 + 2] = col.b;
          }
          if (layer.list.length > 0) {
            (layer.geo.attributes.color as THREE.BufferAttribute).needsUpdate = true;
          }
        }
      }

      if (worker && workerReady && workerMaskDirty) {
        workerMaskDirty = false;
        const mask = new Uint8Array(currentSats.length);
        let visCount = 0;
        for (let i = 0; i < currentSats.length; i++) {
          const nid = currentSats[i].obj.NORAD_CAT_ID_STR;
          const keep =
            filterSet === null ||
            filterSet.has(nid) ||
            nid === activeId ||
            nid === conjId1 ||
            nid === conjId2;
          mask[i] = keep ? 1 : 0;
          if (keep) visCount++;
        }
        activeVisibleCount = visCount;
        worker.postMessage({ type: "set_mask", mask }, [mask.buffer]);
      }

      const hiddenIds: string[] = [];
      if (conjId1) hiddenIds.push(conjId1);
      if (conjId2) hiddenIds.push(conjId2);
      if (activeId) hiddenIds.push(activeId);

      // Dispatch Web Worker propagation when ready & idle (paced cleanly at 10k+ scale)
      const workerIntervalMs = activeVisibleCount > 3000 ? 32 : 0;
      if (worker && workerReady) {
        if (!workerBusy && nowMs - lastWorkerDispatchMs >= workerIntervalMs) {
          workerBusy = true;
          lastWorkerDispatchMs = nowMs;
          const transfer: Transferable[] = [];
          const msg: {
            type: "propagate";
            simTimeMs: number;
            frame: OrbitFrame;
            hiddenIds: string[];
            recycleBuffer?: ArrayBuffer;
          } = {
            type: "propagate",
            simTimeMs: simDate.getTime(),
            frame: curFrame,
            hiddenIds,
          };
          if (recycleBuffer) {
            msg.recycleBuffer = recycleBuffer;
            transfer.push(recycleBuffer);
            recycleBuffer = null;
          }
          worker.postMessage(msg, transfer);
        }
      } else if (!worker) {
        for (const layer of fleetLayers) {
          for (let i = 0; i < layer.list.length; i++) {
            const sat = layer.list[i];
            const nid = sat.obj.NORAD_CAT_ID_STR;
            const isHidden =
              nid === conjId1 ||
              nid === conjId2 ||
              nid === activeId ||
              (filterSet !== null && !filterSet.has(nid));
            const sr = isHidden ? null : getSatrec(sat);
            const state = sr ? propagateScenePosition(sr, simDate, gmst, curFrame) : null;
            if (state) {
              layer.positions[i * 3] = state.x;
              layer.positions[i * 3 + 1] = state.y;
              layer.positions[i * 3 + 2] = state.z;
            } else {
              layer.positions[i * 3] = 1e6;
              layer.positions[i * 3 + 1] = 1e6;
              layer.positions[i * 3 + 2] = 1e6;
            }
          }
          if (layer.list.length > 0) {
            (layer.geo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
          }
        }
      }

      // Propagate only the 1-2 focused spacecraft on main thread for exact frame-synced 3D models
      const primarySat = conjId1
        ? (satById.get(conjId1) ?? null)
        : activeId
          ? (satById.get(activeId) ?? null)
          : null;
      const secondarySat = conjId2 ? (satById.get(conjId2) ?? null) : null;
      const primarySr = primarySat ? getSatrec(primarySat) : null;
      const secondarySr = secondarySat ? getSatrec(secondarySat) : null;

      const focusStateA = primarySr
        ? propagateScenePosition(primarySr, simDate, gmst, curFrame)
        : null;
      const focusStateB = secondarySr
        ? propagateScenePosition(secondarySr, simDate, gmst, curFrame)
        : null;

      const aheadDate = primarySr || secondarySr ? new Date(simDate.getTime() + 5_000) : null;

      const meshA = ensureFocusModel("A", primarySat, conjId1 ? "#38bdf8" : "#eef2f6");
      if (meshA && primarySr && focusStateA && aheadDate) {
        posVecA.set(focusStateA.x, focusStateA.y, focusStateA.z);
        const aheadA = propagateScenePosition(primarySr, aheadDate, undefined, curFrame);
        orientSpacecraft(
          meshA,
          posVecA,
          aheadA ? nextVecA.set(aheadA.x, aheadA.y, aheadA.z) : null,
          camera,
        );
        meshA.visible = true;
      } else if (meshA) {
        meshA.visible = false;
      }

      const meshB = ensureFocusModel("B", secondarySat, "#f59e0b");
      if (meshB && secondarySr && focusStateB && aheadDate) {
        posVecB.set(focusStateB.x, focusStateB.y, focusStateB.z);
        const aheadB = propagateScenePosition(secondarySr, aheadDate, undefined, curFrame);
        orientSpacecraft(
          meshB,
          posVecB,
          aheadB ? nextVecB.set(aheadB.x, aheadB.y, aheadB.z) : null,
          camera,
        );
        meshB.visible = true;
      } else if (meshB) {
        meshB.visible = false;
      }

      // Conjunction separation connector line
      if (activeConj && focusStateA && focusStateB) {
        const attr = sepGeo.attributes.position as THREE.BufferAttribute;
        attr.setXYZ(0, focusStateA.x, focusStateA.y, focusStateA.z);
        attr.setXYZ(1, focusStateB.x, focusStateB.y, focusStateB.z);
        attr.needsUpdate = true;
        sepLine.visible = true;
      } else {
        sepLine.visible = false;
      }

      // Single-satellite nadir drop-line, sub-satellite marker & horizon coverage footprint
      if (!activeConj && focusStateA) {
        _fpNadir.set(focusStateA.x, focusStateA.y, focusStateA.z).normalize();
        nadirSurface.copy(_fpNadir).multiplyScalar(1.004);
        const attr = nadirGeo.attributes.position as THREE.BufferAttribute;
        attr.setXYZ(0, focusStateA.x, focusStateA.y, focusStateA.z);
        attr.setXYZ(1, nadirSurface.x, nadirSurface.y, nadirSurface.z);
        attr.needsUpdate = true;
        nadirLine.visible = true;
        subSatMarker.position.copy(nadirSurface);
        subSatMarker.visible = true;

        const lambda = computeHorizonHalfAngleRad(focusStateA.altitudeKm);
        if (lambda > 0.005) {
          const refVec = Math.abs(_fpNadir.y) < 0.99 ? _worldUp : _worldX;
          _fpU.crossVectors(refVec, _fpNadir).normalize();
          _fpV.crossVectors(_fpNadir, _fpU).normalize();

          const cosL = Math.cos(lambda);
          const sinL = Math.sin(lambda);
          const ringR = 1.0036;
          const capR = 1.0032;
          const ringArr = (footprintRingGeo.attributes.position as THREE.BufferAttribute)
            .array as Float32Array;
          const capArr = (footprintCapGeo.attributes.position as THREE.BufferAttribute)
            .array as Float32Array;
          const coneArr = (coverageConeGeo.attributes.position as THREE.BufferAttribute)
            .array as Float32Array;

          const cx = _fpNadir.x * capR;
          const cy = _fpNadir.y * capR;
          const cz = _fpNadir.z * capR;

          for (let i = 0; i < FOOTPRINT_SEGMENTS; i++) {
            const theta = (i / FOOTPRINT_SEGMENTS) * Math.PI * 2;
            const cT = Math.cos(theta);
            const sT = Math.sin(theta);
            _fpDir.set(
              _fpNadir.x * cosL + sinL * (cT * _fpU.x + sT * _fpV.x),
              _fpNadir.y * cosL + sinL * (cT * _fpU.y + sT * _fpV.y),
              _fpNadir.z * cosL + sinL * (cT * _fpU.z + sT * _fpV.z),
            );
            ringArr[i * 3] = _fpDir.x * ringR;
            ringArr[i * 3 + 1] = _fpDir.y * ringR;
            ringArr[i * 3 + 2] = _fpDir.z * ringR;
          }

          // Multi-ring geodesic spherical cap so the footprint hugs Earth's curvature at LEO, MEO, and GEO
          let capOffset = 0;
          for (let r = 1; r <= FOOTPRINT_RINGS; r++) {
            const phiOuter = (r / FOOTPRINT_RINGS) * lambda;
            const cosOut = Math.cos(phiOuter);
            const sinOut = Math.sin(phiOuter);
            const phiInner = ((r - 1) / FOOTPRINT_RINGS) * lambda;
            const cosIn = Math.cos(phiInner);
            const sinIn = Math.sin(phiInner);

            for (let i = 0; i < FOOTPRINT_SEGMENTS; i++) {
              const next = (i + 1) % FOOTPRINT_SEGMENTS;
              const t1 = (i / FOOTPRINT_SEGMENTS) * Math.PI * 2;
              const t2 = (next / FOOTPRINT_SEGMENTS) * Math.PI * 2;
              const c1 = Math.cos(t1);
              const s1 = Math.sin(t1);
              const c2 = Math.cos(t2);
              const s2 = Math.sin(t2);

              const ox1 = capR * (_fpNadir.x * cosOut + sinOut * (c1 * _fpU.x + s1 * _fpV.x));
              const oy1 = capR * (_fpNadir.y * cosOut + sinOut * (c1 * _fpU.y + s1 * _fpV.y));
              const oz1 = capR * (_fpNadir.z * cosOut + sinOut * (c1 * _fpU.z + s1 * _fpV.z));
              const ox2 = capR * (_fpNadir.x * cosOut + sinOut * (c2 * _fpU.x + s2 * _fpV.x));
              const oy2 = capR * (_fpNadir.y * cosOut + sinOut * (c2 * _fpU.y + s2 * _fpV.y));
              const oz2 = capR * (_fpNadir.z * cosOut + sinOut * (c2 * _fpU.z + s2 * _fpV.z));

              if (r === 1) {
                capArr[capOffset++] = cx;
                capArr[capOffset++] = cy;
                capArr[capOffset++] = cz;
                capArr[capOffset++] = ox1;
                capArr[capOffset++] = oy1;
                capArr[capOffset++] = oz1;
                capArr[capOffset++] = ox2;
                capArr[capOffset++] = oy2;
                capArr[capOffset++] = oz2;
              } else {
                const ix1 = capR * (_fpNadir.x * cosIn + sinIn * (c1 * _fpU.x + s1 * _fpV.x));
                const iy1 = capR * (_fpNadir.y * cosIn + sinIn * (c1 * _fpU.y + s1 * _fpV.y));
                const iz1 = capR * (_fpNadir.z * cosIn + sinIn * (c1 * _fpU.z + s1 * _fpV.z));
                const ix2 = capR * (_fpNadir.x * cosIn + sinIn * (c2 * _fpU.x + s2 * _fpV.x));
                const iy2 = capR * (_fpNadir.y * cosIn + sinIn * (c2 * _fpU.y + s2 * _fpV.y));
                const iz2 = capR * (_fpNadir.z * cosIn + sinIn * (c2 * _fpU.z + s2 * _fpV.z));

                capArr[capOffset++] = ix1;
                capArr[capOffset++] = iy1;
                capArr[capOffset++] = iz1;
                capArr[capOffset++] = ox1;
                capArr[capOffset++] = oy1;
                capArr[capOffset++] = oz1;
                capArr[capOffset++] = ox2;
                capArr[capOffset++] = oy2;
                capArr[capOffset++] = oz2;

                capArr[capOffset++] = ix1;
                capArr[capOffset++] = iy1;
                capArr[capOffset++] = iz1;
                capArr[capOffset++] = ox2;
                capArr[capOffset++] = oy2;
                capArr[capOffset++] = oz2;
                capArr[capOffset++] = ix2;
                capArr[capOffset++] = iy2;
                capArr[capOffset++] = iz2;
              }
            }
          }

          for (let i = 0; i < FOOTPRINT_SEGMENTS; i++) {
            const next = (i + 1) % FOOTPRINT_SEGMENTS;
            const x1 = ringArr[i * 3];
            const y1 = ringArr[i * 3 + 1];
            const z1 = ringArr[i * 3 + 2];
            const x2 = ringArr[next * 3];
            const y2 = ringArr[next * 3 + 1];
            const z2 = ringArr[next * 3 + 2];

            const base = i * 9;
            // Slant-range coverage cone from spacecraft apex to horizon circle
            coneArr[base] = focusStateA.x;
            coneArr[base + 1] = focusStateA.y;
            coneArr[base + 2] = focusStateA.z;
            coneArr[base + 3] = x1;
            coneArr[base + 4] = y1;
            coneArr[base + 5] = z1;
            coneArr[base + 6] = x2;
            coneArr[base + 7] = y2;
            coneArr[base + 8] = z2;
          }

          (footprintRingGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
          (footprintCapGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
          (coverageConeGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
          footprintRingLine.visible = true;
          footprintCapMesh.visible = true;
          coverageConeMesh.visible = true;
        } else {
          footprintRingLine.visible = false;
          footprintCapMesh.visible = false;
          coverageConeMesh.visible = false;
        }
      } else {
        nadirLine.visible = false;
        subSatMarker.visible = false;
        footprintRingLine.visible = false;
        footprintCapMesh.visible = false;
        coverageConeMesh.visible = false;
      }

      // Ground station pin & live line-of-sight beam
      const curStation = groundStationRef.current;
      if (curStation) {
        const stKey = `${curStation.latDeg.toFixed(4)}:${curStation.lonDeg.toFixed(4)}`;
        const [sx, sy, sz] = latLonToSceneEcef(curStation.latDeg, curStation.lonDeg, 1.005);
        if (stKey !== lastStationKey) {
          lastStationKey = stKey;
          stationPinMesh.position.set(sx, sy, sz);
          stationRingMesh.position.set(sx * 1.001, sy * 1.001, sz * 1.001);
          stationRingMesh.lookAt(sx * 2, sy * 2, sz * 2);
        }
        stationPinMesh.visible = true;
        stationRingMesh.visible = true;
        const ringPulse = prefersReducedMotion ? 1.0 : 1.0 + 0.16 * Math.sin(nowMs * 0.004);
        stationRingMesh.scale.setScalar(ringPulse);

        if (focusStateA) {
          stationWorldPos.set(sx, sy, sz);
          if (curFrame === "eci") {
            stationWorldPos.applyAxisAngle(_worldUp, gmst);
          }
          stationNormal.copy(stationWorldPos).normalize();
          losDelta.set(
            focusStateA.x - stationWorldPos.x,
            focusStateA.y - stationWorldPos.y,
            focusStateA.z - stationWorldPos.z,
          );
          if (losDelta.dot(stationNormal) > 0) {
            const losAttr = losGeo.attributes.position as THREE.BufferAttribute;
            losAttr.setXYZ(0, stationWorldPos.x, stationWorldPos.y, stationWorldPos.z);
            losAttr.setXYZ(1, focusStateA.x, focusStateA.y, focusStateA.z);
            losAttr.needsUpdate = true;
            losLine.visible = true;
          } else {
            losLine.visible = false;
          }
        } else {
          losLine.visible = false;
        }
      } else {
        stationPinMesh.visible = false;
        stationRingMesh.visible = false;
        losLine.visible = false;
        lastStationKey = "";
      }

      const orbitBucket = Math.floor(simDate.getTime() / 30_000);
      if (primarySat && primarySr) {
        const keyA = `${primarySat.obj.NORAD_CAT_ID_STR}:${orbitBucket}:${curFrame}`;
        if (keyA !== lastOrbitKeyA) {
          lastOrbitKeyA = keyA;
          if (worker && workerReady) {
            worker.postMessage({
              type: "sample_orbit_track",
              requestKey: keyA,
              slot: "A",
              noradId: primarySat.obj.NORAD_CAT_ID_STR,
              simTimeMs: simDate.getTime(),
              samples: 160,
              frame: curFrame,
            });
          } else {
            const pts = sampleOrbitTrack(
              primarySr,
              primarySat.obj.MEAN_MOTION,
              simDate,
              160,
              curFrame,
            );
            orbitGeoA.setAttribute("position", new THREE.BufferAttribute(pts, 3));
            orbitGeoA.computeBoundingSphere();
            orbitLineA.visible = pts.length > 0;
          }
        }
      } else if (orbitLineA.visible) {
        orbitLineA.visible = false;
        lastOrbitKeyA = "";
      }

      // 1-orbit ECEF ground track for single selected satellite
      if (!activeConj && primarySat && primarySr) {
        const gtKey = `${primarySat.obj.NORAD_CAT_ID_STR}:${orbitBucket}`;
        if (gtKey !== lastGroundTrackKey) {
          lastGroundTrackKey = gtKey;
          const gtPts = sampleGroundTrack(
            primarySr,
            primarySat.obj.MEAN_MOTION,
            simDate,
            180,
            1.003,
          );
          groundTrackGeo.setAttribute("position", new THREE.BufferAttribute(gtPts, 3));
          groundTrackGeo.computeBoundingSphere();
          groundTrackLine.computeLineDistances();
          groundTrackLine.visible = gtPts.length > 0;
        }
      } else if (groundTrackLine.visible) {
        groundTrackLine.visible = false;
        lastGroundTrackKey = "";
      }

      if (secondarySat && secondarySr) {
        const keyB = `${secondarySat.obj.NORAD_CAT_ID_STR}:${orbitBucket}:${curFrame}`;
        if (keyB !== lastOrbitKeyB) {
          lastOrbitKeyB = keyB;
          if (worker && workerReady) {
            worker.postMessage({
              type: "sample_orbit_track",
              requestKey: keyB,
              slot: "B",
              noradId: secondarySat.obj.NORAD_CAT_ID_STR,
              simTimeMs: simDate.getTime(),
              samples: 160,
              frame: curFrame,
            });
          } else {
            const pts = sampleOrbitTrack(
              secondarySr,
              secondarySat.obj.MEAN_MOTION,
              simDate,
              160,
              curFrame,
            );
            orbitGeoB.setAttribute("position", new THREE.BufferAttribute(pts, 3));
            orbitGeoB.computeBoundingSphere();
            orbitLineB.visible = pts.length > 0;
          }
        }
      } else if (orbitLineB.visible) {
        orbitLineB.visible = false;
        lastOrbitKeyB = "";
      }

      if (activeConj && primarySat && primarySr) {
        const tcaKey = `${conjId1}:${conjId2}:${activeConj.TCA}:${curFrame}`;
        if (tcaKey !== lastTcaKey) {
          lastTcaKey = tcaKey;
          const tcaState = propagateScenePosition(
            primarySr,
            new Date(activeConj.TCA),
            undefined,
            curFrame,
          );
          if (tcaState) {
            tcaMarker.position.set(tcaState.x, tcaState.y, tcaState.z);
            tcaMarker.visible = true;
          } else {
            tcaMarker.visible = false;
          }
        }
        const pulse = prefersReducedMotion ? 1.0 : 1.0 + 0.2 * Math.sin(nowMs * 0.005);
        tcaMarker.scale.setScalar(pulse);
      } else if (tcaMarker.visible) {
        tcaMarker.visible = false;
        lastTcaKey = "";
      }

      // Follow-craft camera target vs Earth-centered target
      if (followRef.current && focusStateA) {
        desiredTarget.set(focusStateA.x, focusStateA.y, focusStateA.z);
        if (prefersReducedMotion) {
          controls.target.copy(desiredTarget);
        } else {
          controls.target.lerp(desiredTarget, 0.14);
        }
      } else if (controls.target.lengthSq() > 0.0001) {
        if (prefersReducedMotion) {
          controls.target.copy(ORIGIN);
        } else {
          controls.target.lerp(ORIGIN, 0.1);
        }
      }

      if (resetNonceRef.current !== lastHandledResetNonce) {
        lastHandledResetNonce = resetNonceRef.current;
        controls.target.copy(ORIGIN);
        flyDesiredCamPos = DEFAULT_CAM_POS.clone();
      }

      if (flyNonceRef.current !== lastHandledFlyNonce) {
        lastHandledFlyNonce = flyNonceRef.current;
        let focusVec: THREE.Vector3 | null = null;
        if (activeConj && primarySat && primarySr) {
          const tcaState = propagateScenePosition(
            primarySr,
            new Date(activeConj.TCA),
            undefined,
            curFrame,
          );
          if (tcaState) {
            focusVec = new THREE.Vector3(tcaState.x, tcaState.y, tcaState.z);
          }
        } else if (focusStateA) {
          focusVec = new THREE.Vector3(focusStateA.x, focusStateA.y, focusStateA.z);
        }
        if (focusVec && focusVec.lengthSq() > 0.01) {
          const dir = focusVec.clone().normalize();
          const dist = followRef.current
            ? focusVec.length() + 0.42
            : Math.max(focusVec.length() + 1.1, 2.15);
          flyDesiredCamPos = dir.multiplyScalar(dist);
        }
      }

      if (flyDesiredCamPos) {
        if (prefersReducedMotion) {
          camera.position.copy(flyDesiredCamPos);
          flyDesiredCamPos = null;
        } else {
          camera.position.lerp(flyDesiredCamPos, 0.08);
          if (camera.position.distanceTo(flyDesiredCamPos) < 0.03) {
            flyDesiredCamPos = null;
          }
        }
      }

      // SGP4 GP vs. OEM Special Perturbations divergence overlay
      const curOemOverlay = oemOverlayRef.current;
      let latestOemDiv: OemDivergenceTelemetry | null = null;
      if (curOemOverlay) {
        const oemKey = `${curOemOverlay.oem.objectName}:${curOemOverlay.oem.startTimeMs}:${curOemOverlay.oem.stopTimeMs}:${curFrame}`;
        if (oemKey !== lastOemTrackKey) {
          lastOemTrackKey = oemKey;
          const oemPts = sampleOemTrack(curOemOverlay.oem, curFrame, 180);
          oemTrackGeo.setAttribute("position", new THREE.BufferAttribute(oemPts, 3));
          oemTrackGeo.computeBoundingSphere();
          oemTrackLine.visible = oemPts.length > 0;
        }
        const oemPt = oemStateToScene(curOemOverlay.oem, simDate, gmst, curFrame);
        const matchedSat = satById.get(curOemOverlay.matchedSatId) ?? null;
        if (oemPt) {
          oemMarker.position.set(oemPt.x, oemPt.y, oemPt.z);
          const camDist = camera.position.distanceTo(oemMarker.position);
          oemMarker.scale.setScalar(THREE.MathUtils.clamp(camDist * 0.42, 0.35, 2.2));
          oemMarker.visible = true;
          if (matchedSat) {
            const matchedSr = getSatrec(matchedSat);
            const gpPt = matchedSr
              ? propagateScenePosition(matchedSr, simDate, gmst, curFrame)
              : null;
            if (gpPt) {
              const divAttr = oemDivGeo.attributes.position as THREE.BufferAttribute;
              divAttr.setXYZ(0, gpPt.x, gpPt.y, gpPt.z);
              divAttr.setXYZ(1, oemPt.x, oemPt.y, oemPt.z);
              divAttr.needsUpdate = true;
              oemDivLine.visible = true;
            } else {
              oemDivLine.visible = false;
            }
            latestOemDiv = matchedSr
              ? computeGpOemDivergence(matchedSr, curOemOverlay.oem, simDate)
              : null;
          } else {
            oemDivLine.visible = false;
          }
        } else {
          oemMarker.visible = false;
          oemDivLine.visible = false;
          latestOemDiv = {
            inWindow: false,
            totalKm: 0,
            radialKm: 0,
            inTrackKm: 0,
            crossTrackKm: 0,
          };
        }
      } else {
        if (oemTrackLine.visible) {
          oemTrackLine.visible = false;
          lastOemTrackKey = "";
        }
        oemMarker.visible = false;
        oemDivLine.visible = false;
      }

      if (nowMs - lastTelemetryPush > 140) {
        lastTelemetryPush = nowMs;
        onTelemetryRef.current(!activeConj ? focusStateA : null);
        onOemDivRef.current?.(latestOemDiv);
      }

      controls.update();
      renderer.render(scene, camera);
    };

    rafId = window.requestAnimationFrame(animate);

    return () => {
      syncFleetRef.current = null;
      window.cancelAnimationFrame(rafId);
      unsubscribeWorker();
      pickingTarget.dispose();
      pickEarthGeo.dispose();
      pickEarthMat.dispose();
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener("webglcontextlost", handleContextLost);
      renderer.domElement.removeEventListener("pointerdown", handlePointerDown);
      renderer.domElement.removeEventListener("pointermove", handlePointerMove);
      renderer.domElement.removeEventListener("pointerleave", handlePointerLeave);
      renderer.domElement.removeEventListener("pointerup", handlePointerUp);
      controls.dispose();
      earthGeo.dispose();
      earthMat.dispose();
      dayTex.dispose();
      normalTex.dispose();
      nightGeo.dispose();
      nightMat.dispose();
      nightTex.dispose();
      cloudsGeo.dispose();
      cloudsMat.dispose();
      cloudsTex.dispose();
      innerAtmoGeo.dispose();
      innerAtmoMat.dispose();
      atmoGeo.dispose();
      atmoMat.dispose();
      skyGeo.dispose();
      skyMat.dispose();
      skyTex.dispose();
      starGeo.dispose();
      starMat.dispose();
      for (const layer of fleetLayers) {
        layer.geo.dispose();
        layer.mat.dispose();
        layer.tex.dispose();
        layer.pickGeo.dispose();
        layer.pickMat.dispose();
      }
      if (focusMeshA) disposeGroup(focusMeshA);
      if (focusMeshB) disposeGroup(focusMeshB);
      orbitGeoA.dispose();
      orbitMatA.dispose();
      orbitGeoB.dispose();
      orbitMatB.dispose();
      sepGeo.dispose();
      sepMat.dispose();
      nadirGeo.dispose();
      nadirMat.dispose();
      subSatGeo.dispose();
      subSatMat.dispose();
      groundTrackGeo.dispose();
      groundTrackMat.dispose();
      stationPinGeo.dispose();
      stationPinMat.dispose();
      stationRingGeo.dispose();
      stationRingMat.dispose();
      losGeo.dispose();
      losMat.dispose();
      footprintRingGeo.dispose();
      footprintRingMat.dispose();
      footprintCapGeo.dispose();
      footprintCapMat.dispose();
      coverageConeGeo.dispose();
      coverageConeMat.dispose();
      oemTrackGeo.dispose();
      oemTrackMat.dispose();
      oemMarkerGeo.dispose();
      oemMarkerMat.dispose();
      oemDivGeo.dispose();
      oemDivMat.dispose();
      tcaGeo.dispose();
      tcaMat.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [simTimeRef]);

  return (
    <div
      ref={containerRef}
      className="globe-canvas"
      data-picking={pickingGroundStation ? "true" : undefined}
      role="application"
      aria-label="Interactive 3D orbital globe (drag to rotate, scroll to zoom, click markers to inspect)"
    />
  );
}

export default OrbitalGlobe;

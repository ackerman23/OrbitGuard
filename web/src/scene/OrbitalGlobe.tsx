import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type * as satellite from "satellite.js";
import type {
  CatalogObject,
  ConjunctionCandidate,
  HoveredSatInfo,
  LiveTelemetry,
} from "../types";
import { computeGmst, initSatrec, propagateScenePosition, sampleOrbitTrack } from "../lib/orbitMath";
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
  selectedId: string | null;
  selectedConjunction: ConjunctionCandidate | null;
  flyNonce: number;
  resetViewNonce: number;
  onSelectObject: (obj: CatalogObject | null) => void;
  onHoverObject?: (info: HoveredSatInfo | null) => void;
  onTelemetryUpdate: (telemetry: LiveTelemetry | null) => void;
}

interface PropagatableSat {
  obj: CatalogObject;
  satrec: satellite.SatRec;
  kind: ObjectClass;
}

const COLOR_PAYLOAD = new THREE.Color("#7dd3fc");
const COLOR_DEBRIS = new THREE.Color("#d6a56e");
const COLOR_STATION = new THREE.Color("#f8fafc");
const COLOR_STALE = new THREE.Color("#f59e0b");
const COLOR_DIM = new THREE.Color("#293548");

const DEFAULT_CAM_POS = new THREE.Vector3(2.55, 1.25, 2.55);

/** Approximate sub-solar direction in ECEF-aligned Three.js coordinates (+Y = North). */
function computeSunDirection(date: Date): THREE.Vector3 {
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
  return new THREE.Vector3(x, y, z).normalize();
}

/** Orient a 3D spacecraft model along its nadir (-radial) and velocity tangent vectors. */
function orientSpacecraft(
  mesh: THREE.Group,
  pos: THREE.Vector3,
  nextPos: THREE.Vector3 | null,
  camera: THREE.Camera,
): void {
  mesh.position.copy(pos);
  const upRadial = pos.clone().normalize();
  const forward = nextPos
    ? nextPos.clone().sub(pos).normalize()
    : new THREE.Vector3(0, 1, 0).cross(upRadial).normalize();

  if (forward.lengthSq() > 0.001) {
    const right = new THREE.Vector3().crossVectors(upRadial, forward).normalize();
    const orthoForward = new THREE.Vector3().crossVectors(right, upRadial).normalize();
    const basis = new THREE.Matrix4().makeBasis(right, upRadial, orthoForward);
    mesh.quaternion.setFromRotationMatrix(basis);
  }

  // Keep the 3D craft clearly readable at both global and zoomed-in close-approach scales
  const camDist = camera.position.distanceTo(pos);
  const scale = THREE.MathUtils.clamp(camDist * 0.017, 0.015, 0.062);
  mesh.scale.setScalar(scale);

  // Face the beacon ring toward the camera for crisp readability
  const beacon = mesh.getObjectByName("beaconRing");
  if (beacon) {
    beacon.lookAt(camera.position);
  }
}

export function OrbitalGlobe({
  objects,
  visibleIds,
  simTimeRef,
  selectedId,
  selectedConjunction,
  flyNonce,
  resetViewNonce,
  onSelectObject,
  onHoverObject,
  onTelemetryUpdate,
}: OrbitalGlobeProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const selectedIdRef = useRef<string | null>(selectedId);
  const selectedConjRef = useRef<ConjunctionCandidate | null>(selectedConjunction);
  const visibleIdsRef = useRef<Set<string> | null>(visibleIds);
  const flyNonceRef = useRef<number>(flyNonce);
  const resetNonceRef = useRef<number>(resetViewNonce);
  const onSelectRef = useRef(onSelectObject);
  const onHoverRef = useRef(onHoverObject);
  const onTelemetryRef = useRef(onTelemetryUpdate);

  selectedIdRef.current = selectedId;
  selectedConjRef.current = selectedConjunction;
  visibleIdsRef.current = visibleIds;
  flyNonceRef.current = flyNonce;
  resetNonceRef.current = resetViewNonce;
  onSelectRef.current = onSelectObject;
  onHoverRef.current = onHoverObject;
  onTelemetryRef.current = onTelemetryUpdate;

  const sats = useMemo<PropagatableSat[]>(() => {
    const list: PropagatableSat[] = [];
    for (const obj of objects) {
      const satrec = initSatrec(obj);
      if (satrec) {
        list.push({ obj, satrec, kind: classifyObject(obj) });
      }
    }
    return list;
  }, [objects]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const satById = new Map<string, PropagatableSat>();
    const byClass: Record<ObjectClass, PropagatableSat[]> = {
      payload: [],
      debris: [],
      station: [],
    };
    for (const s of sats) {
      satById.set(s.obj.NORAD_CAT_ID_STR, s);
      byClass[s.kind].push(s);
    }

    THREE.ColorManagement.enabled = true;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#080d17");

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    const camera = new THREE.PerspectiveCamera(39, width / height, 0.03, 140);
    const initSunDir = computeSunDirection(simTimeRef.current);
    const initCamDir = initSunDir
      .clone()
      .applyAxisAngle(new THREE.Vector3(0, 1, 0), THREE.MathUtils.degToRad(-42))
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

    const prefersReducedMotion =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !prefersReducedMotion;
    controls.dampingFactor = 0.06;
    controls.minDistance = 1.16;
    controls.maxDistance = 18;
    controls.enablePan = false;

    // Celestial sphere group rotates by -GMST in ECEF mode so stars obey sidereal motion
    const celestialGroup = new THREE.Group();
    scene.add(celestialGroup);

    // Realistic deep-space celestial skydome (subtle Milky Way band + solar zodiacal scatter)
    const skyGeo = new THREE.SphereGeometry(95, 48, 32);
    const skyMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      uniforms: {
        uSunDir: { value: initSunDir.clone() },
      },
      vertexShader: `
        varying vec3 vDir;
        void main() {
          vDir = normalize(position);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        uniform vec3 uSunDir;
        varying vec3 vDir;

        float hash(vec3 p) {
          p = fract(p * 0.3183099 + 0.1);
          p *= 17.0;
          return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
        }

        float noise(vec3 x) {
          vec3 i = floor(x);
          vec3 f = fract(x);
          f = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(
              mix(hash(i + vec3(0,0,0)), hash(i + vec3(1,0,0)), f.x),
              mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x),
              f.y
            ),
            mix(
              mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x),
              mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x),
              f.y
            ),
            f.z
          );
        }

        float fbm(vec3 p) {
          float v = 0.0;
          float a = 0.5;
          for (int i = 0; i < 4; i++) {
            v += a * noise(p);
            p = p * 2.08 + vec3(13.1, 7.7, 5.3);
            a *= 0.5;
          }
          return v;
        }

        void main() {
          vec3 dir = normalize(vDir);

          vec3 col = mix(vec3(0.032, 0.048, 0.082), vec3(0.052, 0.078, 0.125), 0.5 + 0.5 * dir.y);

          vec3 galNormal = normalize(vec3(0.32, 0.52, -0.79));
          float galLat = abs(dot(dir, galNormal));
          float band = exp(-galLat * galLat * 14.0);
          float cloud = fbm(dir * 3.8);
          float dustLane = smoothstep(0.42, 0.72, fbm(dir * 7.5 + vec3(4.2)));
          vec3 mwColor = mix(vec3(0.11, 0.16, 0.26), vec3(0.24, 0.27, 0.34), cloud);
          col += mwColor * band * (0.52 + 0.55 * cloud) * (1.0 - 0.38 * dustLane);

          float sunAlign = max(dot(dir, normalize(uSunDir)), 0.0);
          col += vec3(0.16, 0.22, 0.34) * pow(sunAlign, 8.0) * 0.45;
          col += vec3(0.38, 0.42, 0.48) * pow(sunAlign, 64.0) * 0.55;

          gl_FragColor = vec4(col, 1.0);
        }
      `,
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

    // Balanced day/night terminator lighting: clear night shadow while continents stay distinguishable
    const hemiLight = new THREE.HemisphereLight("#6b93c2", "#17263d", 0.52);
    scene.add(hemiLight);

    const sunDirInit = computeSunDirection(simTimeRef.current);
    const sun = new THREE.DirectionalLight("#fffaf0", 2.95);
    sun.position.copy(sunDirInit.clone().multiplyScalar(12));
    scene.add(sun);

    const nightFill = new THREE.DirectionalLight("#567fb3", 0.28);
    nightFill.position.copy(sunDirInit.clone().multiplyScalar(-10));
    scene.add(nightFill);

    // Real NASA photographic Earth textures (matte natural PBR, zero ocean glare)
    const loader = new THREE.TextureLoader();
    const dayTex = loader.load("./textures/earth_day.jpg");
    dayTex.colorSpace = THREE.SRGBColorSpace;
    dayTex.anisotropy = 8;

    const normalTex = loader.load("./textures/earth_normal.jpg");
    const cloudsTex = loader.load("./textures/earth_clouds.png");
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
    earthMesh.rotation.y = Math.PI;
    scene.add(earthMesh);

    // Real NASA cloud deck
    const cloudsGeo = new THREE.SphereGeometry(1.007, 64, 48);
    const cloudsMat = new THREE.MeshPhongMaterial({
      map: cloudsTex,
      color: new THREE.Color("#ffffff"),
      transparent: true,
      opacity: 0.52,
      depthWrite: false,
    });
    const cloudsMesh = new THREE.Mesh(cloudsGeo, cloudsMat);
    cloudsMesh.rotation.y = Math.PI;
    scene.add(cloudsMesh);

    // Inner horizon atmospheric scatter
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

    // Outer Rayleigh atmospheric limb glow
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

    // Typed fleet reticle layers (diamond for payloads, cross for R/B debris, crosshair for stations)
    interface FleetLayer {
      kind: ObjectClass;
      list: PropagatableSat[];
      positions: Float32Array;
      colors: Float32Array;
      geo: THREE.BufferGeometry;
      mat: THREE.PointsMaterial;
      tex: THREE.CanvasTexture;
      points: THREE.Points;
    }

    const fleetLayers: FleetLayer[] = (["payload", "debris", "station"] as const).map((kind) => {
      const list = byClass[kind];
      const count = Math.max(list.length, 1);
      const positions = new Float32Array(count * 3);
      const colors = new Float32Array(count * 3);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      const tex = createMarkerTexture(kind);
      const mat = new THREE.PointsMaterial({
        map: tex,
        vertexColors: true,
        size: kind === "station" ? 0.088 : kind === "payload" ? 0.064 : 0.056,
        sizeAttenuation: true,
        transparent: true,
        alphaTest: 0.12,
        depthWrite: false,
      });
      const points = new THREE.Points(geo, mat);
      points.frustumCulled = false;
      scene.add(points);
      return { kind, list, positions, colors, geo, mat, tex, points };
    });

    // Dynamic 3D miniature spacecraft models for selected object or active conjunction pair
    let focusMeshA: THREE.Group | null = null;
    let focusMeshAKind: string = "";
    let focusMeshB: THREE.Group | null = null;
    let focusMeshBKind: string = "";

    const ensureFocusModel = (
      slot: "A" | "B",
      sat: PropagatableSat | null,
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
      } else {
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
      }
    };

    // Primary & secondary 1-orbit ribbons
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
    ): { sat: PropagatableSat; rect: DOMRect } | null => {
      if (sats.length === 0) return null;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);

      let bestDist = Infinity;
      let bestSat: PropagatableSat | null = null;
      for (const layer of fleetLayers) {
        if (layer.list.length === 0) continue;
        const hits = raycaster.intersectObject(layer.points, false);
        if (hits.length > 0 && hits[0].index !== undefined && hits[0].index < layer.list.length) {
          if (hits[0].distance < bestDist) {
            bestDist = hits[0].distance;
            bestSat = layer.list[hits[0].index];
          }
        }
      }
      return bestSat ? { sat: bestSat, rect } : null;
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
        const live = propagateScenePosition(hit.sat.satrec, simTimeRef.current);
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
      if (moved > 5 || sats.length === 0) return;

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

    let lastOrbitKeyA = "";
    let lastOrbitKeyB = "";
    let lastTcaKey = "";
    let lastTelemetryPush = 0;
    let lastSunBucket = -1;
    let rafId = 0;

    const posVecA = new THREE.Vector3();
    const nextVecA = new THREE.Vector3();
    const posVecB = new THREE.Vector3();
    const nextVecB = new THREE.Vector3();

    const animate = (nowMs: number) => {
      rafId = window.requestAnimationFrame(animate);
      const simDate = simTimeRef.current;
      const gmst = computeGmst(simDate);
      celestialGroup.rotation.y = -gmst;
      const aheadDate = new Date(simDate.getTime() + 5_000);
      const activeConj = selectedConjRef.current;
      const activeId = selectedIdRef.current;
      const filterSet = visibleIdsRef.current;

      const sunBucket = Math.floor(simDate.getTime() / 60_000);
      if (sunBucket !== lastSunBucket) {
        lastSunBucket = sunBucket;
        const sunDir = computeSunDirection(simDate);
        sun.position.copy(sunDir.clone().multiplyScalar(12));
        nightFill.position.copy(sunDir.clone().multiplyScalar(-10));
        skyMat.uniforms.uSunDir.value.copy(sunDir);
      }

      const conjId1 = activeConj?.OBJECT1.OBJECT_DESIGNATOR ?? null;
      const conjId2 = activeConj?.OBJECT2.OBJECT_DESIGNATOR ?? null;

      let selectedSat: PropagatableSat | null = null;
      let selectedTelemetry: LiveTelemetry | null = null;
      let primaryState: LiveTelemetry | null = null;
      let secondaryState: LiveTelemetry | null = null;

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
          const state = propagateScenePosition(sat.satrec, simDate, gmst);

          const isConj1 = conjId1 !== null && nid === conjId1;
          const isConj2 = conjId2 !== null && nid === conjId2;
          const isSelected = activeId !== null && nid === activeId;
          const isFocused3D = isConj1 || isConj2 || isSelected;
          const isVisible = filterSet === null || filterSet.has(nid) || isFocused3D;

          if (state && isSelected) {
            selectedSat = sat;
            selectedTelemetry = state;
          }
          if (state && isConj1) {
            primaryState = state;
          }
          if (state && isConj2) {
            secondaryState = state;
          }

          if (state && !isFocused3D) {
            layer.positions[i * 3] = state.x;
            layer.positions[i * 3 + 1] = state.y;
            layer.positions[i * 3 + 2] = state.z;

            const col = !isVisible
              ? COLOR_DIM
              : sat.obj.STALE_WARNING
                ? COLOR_STALE
                : defaultColor;
            layer.colors[i * 3] = col.r;
            layer.colors[i * 3 + 1] = col.g;
            layer.colors[i * 3 + 2] = col.b;
          } else {
            // Hide out-of-range or promoted-to-3D objects inside Earth's center
            layer.positions[i * 3] = 0;
            layer.positions[i * 3 + 1] = 0;
            layer.positions[i * 3 + 2] = 0;
            layer.colors[i * 3] = 0;
            layer.colors[i * 3 + 1] = 0;
            layer.colors[i * 3 + 2] = 0;
          }
        }

        if (layer.list.length > 0) {
          (layer.geo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
          (layer.geo.attributes.color as THREE.BufferAttribute).needsUpdate = true;
        }
      }

      // Render procedural 3D miniature spacecraft for active focus object(s)
      const primarySat = conjId1 ? (satById.get(conjId1) ?? null) : selectedSat;
      const secondarySat = conjId2 ? (satById.get(conjId2) ?? null) : null;
      const focusStateA = conjId1 ? primaryState : selectedTelemetry;

      const meshA = ensureFocusModel("A", primarySat, conjId1 ? "#38bdf8" : "#eef2f6");
      if (meshA && primarySat && focusStateA) {
        posVecA.set(focusStateA.x, focusStateA.y, focusStateA.z);
        const aheadA = propagateScenePosition(primarySat.satrec, aheadDate);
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
      if (meshB && secondarySat && secondaryState) {
        posVecB.set(secondaryState.x, secondaryState.y, secondaryState.z);
        const aheadB = propagateScenePosition(secondarySat.satrec, aheadDate);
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

      const orbitBucket = Math.floor(simDate.getTime() / 30_000);
      if (primarySat) {
        const keyA = `${primarySat.obj.NORAD_CAT_ID_STR}:${orbitBucket}`;
        if (keyA !== lastOrbitKeyA) {
          lastOrbitKeyA = keyA;
          const pts = sampleOrbitTrack(primarySat.satrec, primarySat.obj.MEAN_MOTION, simDate);
          orbitGeoA.setAttribute("position", new THREE.BufferAttribute(pts, 3));
          orbitGeoA.computeBoundingSphere();
          orbitLineA.visible = pts.length > 0;
        }
      } else if (orbitLineA.visible) {
        orbitLineA.visible = false;
        lastOrbitKeyA = "";
      }

      if (secondarySat) {
        const keyB = `${secondarySat.obj.NORAD_CAT_ID_STR}:${orbitBucket}`;
        if (keyB !== lastOrbitKeyB) {
          lastOrbitKeyB = keyB;
          const pts = sampleOrbitTrack(secondarySat.satrec, secondarySat.obj.MEAN_MOTION, simDate);
          orbitGeoB.setAttribute("position", new THREE.BufferAttribute(pts, 3));
          orbitGeoB.computeBoundingSphere();
          orbitLineB.visible = pts.length > 0;
        }
      } else if (orbitLineB.visible) {
        orbitLineB.visible = false;
        lastOrbitKeyB = "";
      }

      if (activeConj && primarySat) {
        const tcaKey = `${conjId1}:${conjId2}:${activeConj.TCA}`;
        if (tcaKey !== lastTcaKey) {
          lastTcaKey = tcaKey;
          const tcaState = propagateScenePosition(primarySat.satrec, new Date(activeConj.TCA));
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

      if (resetNonceRef.current !== lastHandledResetNonce) {
        lastHandledResetNonce = resetNonceRef.current;
        flyDesiredCamPos = DEFAULT_CAM_POS.clone();
      }

      if (flyNonceRef.current !== lastHandledFlyNonce) {
        lastHandledFlyNonce = flyNonceRef.current;
        let focusVec: THREE.Vector3 | null = null;
        if (activeConj && primarySat) {
          const tcaState = propagateScenePosition(primarySat.satrec, new Date(activeConj.TCA));
          if (tcaState) {
            focusVec = new THREE.Vector3(tcaState.x, tcaState.y, tcaState.z);
          }
        } else if (selectedSat) {
          const curState = propagateScenePosition(selectedSat.satrec, simDate);
          if (curState) {
            focusVec = new THREE.Vector3(curState.x, curState.y, curState.z);
          }
        }
        if (focusVec && focusVec.lengthSq() > 0.01) {
          const dir = focusVec.clone().normalize();
          const dist = Math.max(focusVec.length() + 1.1, 2.15);
          flyDesiredCamPos = dir.multiplyScalar(dist);
        }
      }

      if (flyDesiredCamPos) {
        if (prefersReducedMotion) {
          camera.position.copy(flyDesiredCamPos);
          flyDesiredCamPos = null;
        } else {
          camera.position.lerp(flyDesiredCamPos, 0.075);
          if (camera.position.distanceTo(flyDesiredCamPos) < 0.03) {
            flyDesiredCamPos = null;
          }
        }
      }

      if (nowMs - lastTelemetryPush > 120) {
        lastTelemetryPush = nowMs;
        onTelemetryRef.current(selectedTelemetry);
      }

      controls.update();
      renderer.render(scene, camera);
    };

    rafId = window.requestAnimationFrame(animate);

    return () => {
      window.cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener("pointerdown", handlePointerDown);
      renderer.domElement.removeEventListener("pointermove", handlePointerMove);
      renderer.domElement.removeEventListener("pointerleave", handlePointerLeave);
      renderer.domElement.removeEventListener("pointerup", handlePointerUp);
      controls.dispose();
      earthGeo.dispose();
      earthMat.dispose();
      dayTex.dispose();
      normalTex.dispose();
      cloudsGeo.dispose();
      cloudsMat.dispose();
      cloudsTex.dispose();
      innerAtmoGeo.dispose();
      innerAtmoMat.dispose();
      atmoGeo.dispose();
      atmoMat.dispose();
      skyGeo.dispose();
      skyMat.dispose();
      starGeo.dispose();
      starMat.dispose();
      for (const layer of fleetLayers) {
        layer.geo.dispose();
        layer.mat.dispose();
        layer.tex.dispose();
      }
      if (focusMeshA) disposeGroup(focusMeshA);
      if (focusMeshB) disposeGroup(focusMeshB);
      orbitGeoA.dispose();
      orbitMatA.dispose();
      orbitGeoB.dispose();
      orbitMatB.dispose();
      tcaGeo.dispose();
      tcaMat.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [sats, simTimeRef]);

  return (
    <div
      ref={containerRef}
      className="globe-canvas"
      role="application"
      aria-label="Interactive 3D orbital globe (drag to rotate, scroll to zoom, click markers to inspect)"
    />
  );
}

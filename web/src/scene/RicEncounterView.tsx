import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import * as satellite from "satellite.js";
import type { CatalogObject, ConjunctionCandidate } from "../types";
import type { ParsedCdm } from "../lib/cdmParser";
import { initSatrec } from "../lib/orbitMath";

interface RicEncounterViewProps {
  candidate: ConjunctionCandidate;
  objectsById: Map<string, CatalogObject>;
  simTimeRef: React.MutableRefObject<Date>;
  cdmOverride?: ParsedCdm | null;
  onBackToGlobe: () => void;
}

/** Map right-handed RIC (R, I, C) km -> Three.js (X=I, Y=R, Z=-C). */
function ricToScene(r: number, i: number, c: number, out: THREE.Vector3): THREE.Vector3 {
  return out.set(i, r, -c);
}

/** Project TEME relative vector into Object 1's RIC basis at `date`. */
function computeRicAtDate(
  satA: satellite.SatRec,
  satB: satellite.SatRec,
  date: Date,
): [number, number, number] | null {
  const pvA = satellite.propagate(satA, date);
  const pvB = satellite.propagate(satB, date);
  if (
    !pvA ||
    !pvB ||
    typeof pvA.position === "boolean" ||
    typeof pvA.velocity === "boolean" ||
    typeof pvB.position === "boolean"
  ) {
    return null;
  }
  const r1 = pvA.position;
  const v1 = pvA.velocity;
  const r2 = pvB.position;

  const rNorm = Math.hypot(r1.x, r1.y, r1.z);
  if (rNorm < 1e-6) return null;
  const rx = r1.x / rNorm;
  const ry = r1.y / rNorm;
  const rz = r1.z / rNorm;

  const hx = r1.y * v1.z - r1.z * v1.y;
  const hy = r1.z * v1.x - r1.x * v1.z;
  const hz = r1.x * v1.y - r1.y * v1.x;
  const hNorm = Math.hypot(hx, hy, hz);
  if (hNorm < 1e-6) return null;
  const cx = hx / hNorm;
  const cy = hy / hNorm;
  const cz = hz / hNorm;

  // I = C x R
  const ix = cy * rz - cz * ry;
  const iy = cz * rx - cx * rz;
  const iz = cx * ry - cy * rx;

  const dx = r2.x - r1.x;
  const dy = r2.y - r1.y;
  const dz = r2.z - r1.z;

  return [
    dx * rx + dy * ry + dz * rz,
    dx * ix + dy * iy + dz * iz,
    dx * cx + dy * cy + dz * cz,
  ];
}

/**
 * Project diagonal RIC covariance onto the 2D B-plane perpendicular to `vRelRic`
 * and estimate 2D Foster collision probability over the circular HBR disk.
 */
function estimateBplanePc(
  missRic: [number, number, number],
  vRelRic: [number, number, number],
  sigmaR: number,
  sigmaI: number,
  sigmaC: number,
  hbrKm: number,
): number {
  const vMag = Math.hypot(vRelRic[0], vRelRic[1], vRelRic[2]);
  if (vMag < 1e-9 || sigmaR <= 0 || sigmaI <= 0 || sigmaC <= 0 || hbrKm <= 0) {
    return 0;
  }
  // Unit relative velocity (normal to B-plane)
  const k = [vRelRic[0] / vMag, vRelRic[1] / vMag, vRelRic[2] / vMag];
  // First B-plane axis e1 perpendicular to k
  const ref = Math.abs(k[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  let e1 = [
    ref[1] * k[2] - ref[2] * k[1],
    ref[2] * k[0] - ref[0] * k[2],
    ref[0] * k[1] - ref[1] * k[0],
  ];
  const e1Mag = Math.hypot(e1[0], e1[1], e1[2]) || 1;
  e1 = [e1[0] / e1Mag, e1[1] / e1Mag, e1[2] / e1Mag];
  const e2 = [
    k[1] * e1[2] - k[2] * e1[1],
    k[2] * e1[0] - k[0] * e1[2],
    k[0] * e1[1] - k[1] * e1[0],
  ];

  // Miss vector projected onto B-plane
  const bx = missRic[0] * e1[0] + missRic[1] * e1[1] + missRic[2] * e1[2];
  const by = missRic[0] * e2[0] + missRic[1] * e2[1] + missRic[2] * e2[2];

  // 2x2 projected covariance C_B = E * diag(sR^2, sI^2, sC^2) * E^T
  const vR = sigmaR * sigmaR;
  const vI = sigmaI * sigmaI;
  const vC = sigmaC * sigmaC;
  const c11 = e1[0] * e1[0] * vR + e1[1] * e1[1] * vI + e1[2] * e1[2] * vC;
  const c22 = e2[0] * e2[0] * vR + e2[1] * e2[1] * vI + e2[2] * e2[2] * vC;
  const c12 = e1[0] * e2[0] * vR + e1[1] * e2[1] * vI + e1[2] * e2[2] * vC;

  const det = c11 * c22 - c12 * c12;
  if (det <= 1e-24) return 0;
  const inv11 = c22 / det;
  const inv22 = c11 / det;
  const inv12 = -c12 / det;

  // Polar midpoint integration over HBR disk (16 radial x 32 angular cells)
  const nR = 16;
  const nT = 32;
  const dR = hbrKm / nR;
  const dT = (2 * Math.PI) / nT;
  const normConst = 1 / (2 * Math.PI * Math.sqrt(det));

  let sum = 0;
  for (let ir = 0; ir < nR; ir++) {
    const r = (ir + 0.5) * dR;
    for (let it = 0; it < nT; it++) {
      const th = (it + 0.5) * dT;
      const dx = r * Math.cos(th) - bx;
      const dy = r * Math.sin(th) - by;
      const q = dx * dx * inv11 + 2 * dx * dy * inv12 + dy * dy * inv22;
      if (q < 80) {
        sum += Math.exp(-0.5 * q) * r * dR * dT;
      }
    }
  }
  return Math.min(1, Math.max(0, normConst * sum));
}

export function RicEncounterView({
  candidate,
  objectsById,
  simTimeRef,
  cdmOverride = null,
  onBackToGlobe,
}: RicEncounterViewProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  // Initialize default 1-sigma values from CDM 6x6 covariance or empirical SGP4 drift band
  const defaultSigmas = useMemo(() => {
    if (cdmOverride) {
      return {
        r: Number(Math.max(0.01, cdmOverride.combinedSigmaRtnM[0] / 1000).toFixed(3)),
        i: Number(Math.max(0.01, cdmOverride.combinedSigmaRtnM[1] / 1000).toFixed(3)),
        c: Number(Math.max(0.01, cdmOverride.combinedSigmaRtnM[2] / 1000).toFixed(3)),
      };
    }
    const driftHi = candidate.COMBINED_INTRACK_DRIFT_KM?.[1] ?? 3.6;
    const sI = Math.min(4.0, Math.max(0.25, Number((driftHi / 3).toFixed(2))));
    const sR = Number(Math.max(0.08, sI * 0.16).toFixed(2));
    const sC = Number(Math.max(0.12, sI * 0.28).toFixed(2));
    return { r: sR, i: sI, c: sC };
  }, [candidate, cdmOverride]);

  const [sigmaR, setSigmaR] = useState(defaultSigmas.r);
  const [sigmaI, setSigmaI] = useState(defaultSigmas.i);
  const [sigmaC, setSigmaC] = useState(defaultSigmas.c);
  const [sigmaMult, setSigmaMult] = useState<1 | 3>(3);
  const [showBplane, setShowBplane] = useState(true);
  const [showEllipsoid, setShowEllipsoid] = useState(true);

  useEffect(() => {
    setSigmaR(defaultSigmas.r);
    setSigmaI(defaultSigmas.i);
    setSigmaC(defaultSigmas.c);
  }, [defaultSigmas]);

  const sigmaRef = useRef({ r: sigmaR, i: sigmaI, c: sigmaC, mult: sigmaMult, showBplane, showEllipsoid });
  sigmaRef.current = { r: sigmaR, i: sigmaI, c: sigmaC, mult: sigmaMult, showBplane, showEllipsoid };

  // Precompute satrecs + RIC trajectory and B-plane velocity vector at TCA
  const encounterData = useMemo(() => {
    const objA = objectsById.get(candidate.OBJECT1.OBJECT_DESIGNATOR);
    const objB = objectsById.get(candidate.OBJECT2.OBJECT_DESIGNATOR);
    const satA = objA ? initSatrec(objA) : null;
    const satB = objB ? initSatrec(objB) : null;
    const tcaMs = new Date(candidate.TCA).getTime();
    const missRic = candidate.RELATIVE_POSITION_RIC_KM;

    // Estimate relative velocity in RIC at TCA via CDM or central finite difference (±0.5 s)
    let vRelRic: [number, number, number] = [0, candidate.RELATIVE_SPEED_KMS, 0];
    if (cdmOverride) {
      vRelRic = [
        cdmOverride.relVelRtnMs[0] / 1000,
        cdmOverride.relVelRtnMs[1] / 1000,
        cdmOverride.relVelRtnMs[2] / 1000,
      ];
    } else if (satA && satB) {
      const pMinus = computeRicAtDate(satA, satB, new Date(tcaMs - 500));
      const pPlus = computeRicAtDate(satA, satB, new Date(tcaMs + 500));
      if (pMinus && pPlus) {
        vRelRic = [pPlus[0] - pMinus[0], pPlus[1] - pMinus[1], pPlus[2] - pMinus[2]];
      }
    } else {
      // Fallback: pick unit vector perpendicular to missRic scaled by relative speed
      const mr = new THREE.Vector3(missRic[0], missRic[1], missRic[2]);
      const ref = Math.abs(mr.x) < 0.9 * mr.length() ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
      const perp = ref.cross(mr).normalize().multiplyScalar(candidate.RELATIVE_SPEED_KMS);
      vRelRic = [perp.x, perp.y, perp.z];
    }

    // Sample relative trajectory over TCA ± 6 s (focused around the screening sphere)
    const spanSec = Math.min(20, Math.max(2.5, (candidate.SCREENING_THRESHOLD_KM * 2.5) / Math.max(candidate.RELATIVE_SPEED_KMS, 0.5)));
    const steps = 120;
    const trackPts: number[] = [];
    const tmp = new THREE.Vector3();

    for (let i = 0; i <= steps; i++) {
      const dt = -spanSec + (2 * spanSec * i) / steps;
      let ric: [number, number, number] | null = null;
      if (satA && satB) {
        ric = computeRicAtDate(satA, satB, new Date(tcaMs + dt * 1000));
      }
      if (!ric) {
        ric = [
          missRic[0] + vRelRic[0] * dt,
          missRic[1] + vRelRic[1] * dt,
          missRic[2] + vRelRic[2] * dt,
        ];
      }
      ricToScene(ric[0], ric[1], ric[2], tmp);
      trackPts.push(tmp.x, tmp.y, tmp.z);
    }

    return {
      satA,
      satB,
      tcaMs,
      missRic,
      vRelRic,
      trackPositions: new Float32Array(trackPts),
    };
  }, [candidate, objectsById]);

  const interactivePc = useMemo(() => {
    const hbrKm = candidate.HBR_KM ?? 0.02;
    return estimateBplanePc(
      encounterData.missRic,
      encounterData.vRelRic,
      sigmaR,
      sigmaI,
      sigmaC,
      hbrKm,
    );
  }, [candidate.HBR_KM, encounterData.missRic, encounterData.vRelRic, sigmaR, sigmaI, sigmaC]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const threshKm = Math.max(candidate.SCREENING_THRESHOLD_KM, candidate.MISS_DISTANCE_KM * 1.4, 2.0);
    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#070c16");

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.01, threshKm * 80);
    camera.position.set(threshKm * 1.85, threshKm * 1.25, threshKm * 2.15);

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.minDistance = Math.max(0.25, threshKm * 0.15);
    controls.maxDistance = threshKm * 14;

    scene.add(new THREE.AmbientLight("#94a3b8", 0.9));
    const keyLight = new THREE.DirectionalLight("#ffffff", 1.4);
    keyLight.position.set(threshKm * 4, threshKm * 5, threshKm * 3);
    scene.add(keyLight);

    // Subtle reference grid in the I-C horizontal plane (R = 0)
    const gridHelper = new THREE.GridHelper(threshKm * 3, 12, "#24344d", "#152033");
    scene.add(gridHelper);

    // RIC axes (R = +Y rose, I = +X green, C = -Z blue)
    const axisLen = threshKm * 1.35;
    const makeAxis = (dir: THREE.Vector3, color: string) => {
      const geo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0, 0),
        dir.clone().multiplyScalar(axisLen),
      ]);
      const mat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.78 });
      const line = new THREE.Line(geo, mat);
      scene.add(line);
      return { geo, mat };
    };
    const axisR = makeAxis(new THREE.Vector3(0, 1, 0), "#fb7185");
    const axisI = makeAxis(new THREE.Vector3(1, 0, 0), "#4ade80");
    const axisC = makeAxis(new THREE.Vector3(0, 0, -1), "#60a5fa");

    // Object 1 at origin + translucent screening sphere
    const obj1Geo = new THREE.SphereGeometry(Math.max(0.06, threshKm * 0.028), 20, 20);
    const obj1Mat = new THREE.MeshStandardMaterial({
      color: "#38bdf8",
      emissive: "#0284c7",
      emissiveIntensity: 0.45,
      roughness: 0.3,
    });
    scene.add(new THREE.Mesh(obj1Geo, obj1Mat));

    const screenSphereGeo = new THREE.SphereGeometry(threshKm, 36, 24);
    const screenSphereMat = new THREE.MeshBasicMaterial({
      color: "#38bdf8",
      transparent: true,
      opacity: 0.055,
      wireframe: true,
      depthWrite: false,
    });
    scene.add(new THREE.Mesh(screenSphereGeo, screenSphereMat));

    // Encounter B-plane disk perpendicular to v_rel
    const vRelScene = ricToScene(
      encounterData.vRelRic[0],
      encounterData.vRelRic[1],
      encounterData.vRelRic[2],
      new THREE.Vector3(),
    ).normalize();
    const bplaneGroup = new THREE.Group();
    if (vRelScene.lengthSq() > 1e-6) {
      bplaneGroup.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), vRelScene);
    }
    const bplaneDiskGeo = new THREE.CircleGeometry(threshKm * 1.05, 64);
    const bplaneDiskMat = new THREE.MeshBasicMaterial({
      color: "#38bdf8",
      transparent: true,
      opacity: 0.09,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    bplaneGroup.add(new THREE.Mesh(bplaneDiskGeo, bplaneDiskMat));

    const bplaneRimGeo = new THREE.RingGeometry(threshKm * 1.04, threshKm * 1.06, 64);
    const bplaneRimMat = new THREE.MeshBasicMaterial({
      color: "#38bdf8",
      transparent: true,
      opacity: 0.5,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    bplaneGroup.add(new THREE.Mesh(bplaneRimGeo, bplaneRimMat));
    scene.add(bplaneGroup);

    // Object 2 relative trajectory line
    const trackGeo = new THREE.BufferGeometry();
    trackGeo.setAttribute("position", new THREE.BufferAttribute(encounterData.trackPositions, 3));
    const trackMat = new THREE.LineBasicMaterial({ color: "#f59e0b", transparent: true, opacity: 0.92 });
    scene.add(new THREE.Line(trackGeo, trackMat));

    // Closest approach miss vector (origin -> TCA point)
    const tcaPos = ricToScene(
      encounterData.missRic[0],
      encounterData.missRic[1],
      encounterData.missRic[2],
      new THREE.Vector3(),
    );
    const missGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), tcaPos]);
    const missMat = new THREE.LineBasicMaterial({ color: "#fb7185", transparent: true, opacity: 0.95 });
    scene.add(new THREE.Line(missGeo, missMat));

    // TCA point marker
    const tcaGeo = new THREE.SphereGeometry(Math.max(0.055, threshKm * 0.024), 16, 16);
    const tcaMat = new THREE.MeshBasicMaterial({ color: "#fb7185" });
    const tcaMesh = new THREE.Mesh(tcaGeo, tcaMat);
    tcaMesh.position.copy(tcaPos);
    scene.add(tcaMesh);

    // Live animated Object 2 marker
    const liveObj2Geo = new THREE.SphereGeometry(Math.max(0.07, threshKm * 0.03), 18, 18);
    const liveObj2Mat = new THREE.MeshStandardMaterial({
      color: "#fbbf24",
      emissive: "#d97706",
      emissiveIntensity: 0.5,
      roughness: 0.25,
    });
    const liveObj2Mesh = new THREE.Mesh(liveObj2Geo, liveObj2Mat);
    liveObj2Mesh.position.copy(tcaPos);
    scene.add(liveObj2Mesh);

    // 3-sigma uncertainty / SGP4 drift ellipsoid centered on Object 2 at TCA
    const ellipsoidGroup = new THREE.Group();
    ellipsoidGroup.position.copy(tcaPos);
    const ellipFillGeo = new THREE.SphereGeometry(1, 32, 24);
    const ellipFillMat = new THREE.MeshStandardMaterial({
      color: "#c084fc",
      transparent: true,
      opacity: 0.16,
      roughness: 0.4,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    ellipsoidGroup.add(new THREE.Mesh(ellipFillGeo, ellipFillMat));

    const ellipWireGeo = new THREE.SphereGeometry(1.002, 18, 12);
    const ellipWireMat = new THREE.MeshBasicMaterial({
      color: "#c084fc",
      transparent: true,
      opacity: 0.42,
      wireframe: true,
      depthWrite: false,
    });
    ellipsoidGroup.add(new THREE.Mesh(ellipWireGeo, ellipWireMat));
    scene.add(ellipsoidGroup);

    const resizeObserver = new ResizeObserver(() => {
      const w = container.clientWidth || window.innerWidth;
      const h = container.clientHeight || window.innerHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    const livePosScratch = new THREE.Vector3();
    let rafId = 0;

    const animate = () => {
      rafId = window.requestAnimationFrame(animate);
      const s = sigmaRef.current;

      bplaneGroup.visible = s.showBplane;
      ellipsoidGroup.visible = s.showEllipsoid;
      // Three.js (X=I, Y=R, Z=-C)
      ellipsoidGroup.scale.set(
        Math.max(0.02, s.i * s.mult),
        Math.max(0.02, s.r * s.mult),
        Math.max(0.02, s.c * s.mult),
      );

      // Sync Object 2 live position with simTimeRef
      const dtSec = (simTimeRef.current.getTime() - encounterData.tcaMs) / 1000;
      let ric: [number, number, number] | null = null;
      if (Math.abs(dtSec) <= 30 && encounterData.satA && encounterData.satB) {
        ric = computeRicAtDate(encounterData.satA, encounterData.satB, simTimeRef.current);
      }
      if (!ric && Math.abs(dtSec) <= 30) {
        ric = [
          encounterData.missRic[0] + encounterData.vRelRic[0] * dtSec,
          encounterData.missRic[1] + encounterData.vRelRic[1] * dtSec,
          encounterData.missRic[2] + encounterData.vRelRic[2] * dtSec,
        ];
      }
      if (ric) {
        ricToScene(ric[0], ric[1], ric[2], livePosScratch);
        liveObj2Mesh.position.copy(livePosScratch);
        liveObj2Mesh.visible = true;
      } else {
        liveObj2Mesh.position.copy(tcaPos);
        liveObj2Mesh.visible = true;
      }

      controls.update();
      renderer.render(scene, camera);
    };

    rafId = window.requestAnimationFrame(animate);

    return () => {
      window.cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      controls.dispose();
      axisR.geo.dispose();
      axisR.mat.dispose();
      axisI.geo.dispose();
      axisI.mat.dispose();
      axisC.geo.dispose();
      axisC.mat.dispose();
      obj1Geo.dispose();
      obj1Mat.dispose();
      screenSphereGeo.dispose();
      screenSphereMat.dispose();
      bplaneDiskGeo.dispose();
      bplaneDiskMat.dispose();
      bplaneRimGeo.dispose();
      bplaneRimMat.dispose();
      trackGeo.dispose();
      trackMat.dispose();
      missGeo.dispose();
      missMat.dispose();
      tcaGeo.dispose();
      tcaMat.dispose();
      liveObj2Geo.dispose();
      liveObj2Mat.dispose();
      ellipFillGeo.dispose();
      ellipFillMat.dispose();
      ellipWireGeo.dispose();
      ellipWireMat.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [candidate, encounterData, simTimeRef]);

  return (
    <div className="ric-stage">
      <div
        ref={containerRef}
        className="globe-canvas"
        role="application"
        aria-label="Interactive 3D RIC encounter B-plane and uncertainty ellipsoid"
      />

      <div className="ric-hud-top">
        <button type="button" className="btn-subtle" onClick={onBackToGlobe}>
          &larr; Back to 3D Globe
        </button>
        <div className="ric-axis-legend mono">
          <span style={{ color: "#fb7185" }}>+R Radial</span>
          <span style={{ color: "#4ade80" }}>+I In-track</span>
          <span style={{ color: "#60a5fa" }}>+C Cross-track</span>
        </div>
      </div>

      <div className="ric-controls-card">
        <div className="ric-controls-head">
          <span className="section-title" style={{ marginBottom: 0 }}>
            Uncertainty Ellipsoid ({sigmaMult}&sigma;)
          </span>
          <div className="ric-toggle-row">
            <button
              type="button"
              className={sigmaMult === 1 ? "chip active" : "chip"}
              onClick={() => setSigmaMult(1)}
            >
              1&sigma;
            </button>
            <button
              type="button"
              className={sigmaMult === 3 ? "chip active" : "chip"}
              onClick={() => setSigmaMult(3)}
            >
              3&sigma;
            </button>
          </div>
        </div>

        <label className="ric-slider-row">
          <span className="mono">
            &sigma;<sub>R</sub> {sigmaR.toFixed(2)} km
          </span>
          <input
            type="range"
            min={0.05}
            max={2.0}
            step={0.05}
            value={sigmaR}
            onChange={(e) => setSigmaR(Number(e.target.value))}
          />
        </label>
        <label className="ric-slider-row">
          <span className="mono">
            &sigma;<sub>I</sub> {sigmaI.toFixed(2)} km
          </span>
          <input
            type="range"
            min={0.1}
            max={5.0}
            step={0.05}
            value={sigmaI}
            onChange={(e) => setSigmaI(Number(e.target.value))}
          />
        </label>
        <label className="ric-slider-row">
          <span className="mono">
            &sigma;<sub>C</sub> {sigmaC.toFixed(2)} km
          </span>
          <input
            type="range"
            min={0.05}
            max={2.5}
            step={0.05}
            value={sigmaC}
            onChange={(e) => setSigmaC(Number(e.target.value))}
          />
        </label>

        <div className="ric-toggles">
          <label className="ric-check">
            <input
              type="checkbox"
              checked={showBplane}
              onChange={(e) => setShowBplane(e.target.checked)}
            />
            <span>B-plane disk</span>
          </label>
          <label className="ric-check">
            <input
              type="checkbox"
              checked={showEllipsoid}
              onChange={(e) => setShowEllipsoid(e.target.checked)}
            />
            <span>Ellipsoid</span>
          </label>
        </div>

        <div className="ric-pc-readout">
          <span className="field-label">Interactive 2D B-plane P<sub>c</sub></span>
          <span className="mono ric-pc-val">
            {interactivePc > 0 ? interactivePc.toExponential(2) : "0.00e+0"}
          </span>
          <span className="field-sub">
            HBR {((candidate.HBR_KM ?? 0.02) * 1000).toFixed(0)} m &middot; exploratory only
          </span>
        </div>
      </div>
    </div>
  );
}

export default RicEncounterView;

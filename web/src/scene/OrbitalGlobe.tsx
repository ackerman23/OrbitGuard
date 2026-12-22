import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type * as satellite from "satellite.js";
import type { CatalogObject, ConjunctionCandidate, LiveTelemetry } from "../types";
import { initSatrec, propagateScenePosition, sampleOrbitTrack } from "../lib/orbitMath";
import { createEarthTexture } from "./earthTexture";

interface OrbitalGlobeProps {
  objects: CatalogObject[];
  visibleIds: Set<string> | null;
  simTimeRef: React.MutableRefObject<Date>;
  selectedId: string | null;
  selectedConjunction: ConjunctionCandidate | null;
  flyNonce: number;
  onSelectObject: (obj: CatalogObject | null) => void;
  onTelemetryUpdate: (telemetry: LiveTelemetry | null) => void;
}

interface PropagatableSat {
  obj: CatalogObject;
  satrec: satellite.SatRec;
}

const COLOR_FRESH = new THREE.Color("#4cc9f0");
const COLOR_STALE = new THREE.Color("#f59e0b");
const COLOR_DIM = new THREE.Color("#1e293b");
const COLOR_PRIMARY = new THREE.Color("#38bdf8");
const COLOR_SECONDARY = new THREE.Color("#fb923c");
const COLOR_SELECTED = new THREE.Color("#ffffff");

export function OrbitalGlobe({
  objects,
  visibleIds,
  simTimeRef,
  selectedId,
  selectedConjunction,
  flyNonce,
  onSelectObject,
  onTelemetryUpdate,
}: OrbitalGlobeProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const selectedIdRef = useRef<string | null>(selectedId);
  const selectedConjRef = useRef<ConjunctionCandidate | null>(selectedConjunction);
  const visibleIdsRef = useRef<Set<string> | null>(visibleIds);
  const flyNonceRef = useRef<number>(flyNonce);
  const onSelectRef = useRef(onSelectObject);
  const onTelemetryRef = useRef(onTelemetryUpdate);

  selectedIdRef.current = selectedId;
  selectedConjRef.current = selectedConjunction;
  visibleIdsRef.current = visibleIds;
  flyNonceRef.current = flyNonce;
  onSelectRef.current = onSelectObject;
  onTelemetryRef.current = onTelemetryUpdate;

  const sats = useMemo<PropagatableSat[]>(() => {
    const list: PropagatableSat[] = [];
    for (const obj of objects) {
      const satrec = initSatrec(obj);
      if (satrec) {
        list.push({ obj, satrec });
      }
    }
    return list;
  }, [objects]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const satById = new Map<string, PropagatableSat>();
    for (const s of sats) {
      satById.set(s.obj.NORAD_CAT_ID_STR, s);
    }

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#04070e");

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.05, 120);
    camera.position.set(2.35, 1.35, 2.55);

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.minDistance = 1.2;
    controls.maxDistance = 18;
    controls.enablePan = false;

    // Subtle starfield
    const starCount = 1200;
    const starPositions = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      const r = 35 + Math.random() * 45;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      starPositions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      starPositions[i * 3 + 1] = r * Math.cos(phi);
      starPositions[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);
    }
    const starGeo = new THREE.BufferGeometry();
    starGeo.setAttribute("position", new THREE.BufferAttribute(starPositions, 3));
    const starMat = new THREE.PointsMaterial({
      color: "#cbd5e1",
      size: 0.14,
      transparent: true,
      opacity: 0.55,
      sizeAttenuation: true,
    });
    scene.add(new THREE.Points(starGeo, starMat));

    // Lighting
    scene.add(new THREE.AmbientLight("#64748b", 1.15));
    const sun = new THREE.DirectionalLight("#f8fafc", 1.85);
    sun.position.set(6, 3, 5);
    scene.add(sun);

    // Earth sphere + Fresnel atmospheric rim
    const earthTexture = createEarthTexture();
    const earthGeo = new THREE.SphereGeometry(1, 64, 48);
    const earthMat = new THREE.MeshPhongMaterial({
      map: earthTexture,
      specular: new THREE.Color("#1e3a5f"),
      shininess: 14,
    });
    scene.add(new THREE.Mesh(earthGeo, earthMat));

    const atmoGeo = new THREE.SphereGeometry(1.028, 64, 48);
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
          gl_FragColor = vec4(0.28, 0.72, 0.96, 1.0) * intensity * 0.85;
        }
      `,
    });
    scene.add(new THREE.Mesh(atmoGeo, atmoMat));

    // Instanced satellite markers
    const satCount = Math.max(sats.length, 1);
    const satGeo = new THREE.SphereGeometry(0.019, 12, 12);
    const satMat = new THREE.MeshBasicMaterial({ color: "#ffffff" });
    const satMesh = new THREE.InstancedMesh(satGeo, satMat, satCount);
    satMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    scene.add(satMesh);

    // Primary & secondary 1-orbit ribbons
    const orbitGeoA = new THREE.BufferGeometry();
    const orbitMatA = new THREE.LineBasicMaterial({
      color: "#38bdf8",
      transparent: true,
      opacity: 0.85,
    });
    const orbitLineA = new THREE.Line(orbitGeoA, orbitMatA);
    orbitLineA.visible = false;
    scene.add(orbitLineA);

    const orbitGeoB = new THREE.BufferGeometry();
    const orbitMatB = new THREE.LineBasicMaterial({
      color: "#fb923c",
      transparent: true,
      opacity: 0.85,
    });
    const orbitLineB = new THREE.Line(orbitGeoB, orbitMatB);
    orbitLineB.visible = false;
    scene.add(orbitLineB);

    // TCA glowing coral encounter marker
    const tcaGeo = new THREE.SphereGeometry(0.032, 16, 16);
    const tcaMat = new THREE.MeshBasicMaterial({
      color: "#ef4444",
      transparent: true,
      opacity: 0.92,
    });
    const tcaMarker = new THREE.Mesh(tcaGeo, tcaMat);
    tcaMarker.visible = false;
    scene.add(tcaMarker);

    // Smooth camera fly-to target state
    let flyDesiredCamPos: THREE.Vector3 | null = null;
    let lastHandledFlyNonce = flyNonceRef.current;

    // Click-to-select raycaster
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let pointerDownPos = { x: 0, y: 0 };

    const handlePointerDown = (e: PointerEvent) => {
      pointerDownPos = { x: e.clientX, y: e.clientY };
      // Cancel active fly-to when user grabs the globe
      flyDesiredCamPos = null;
    };

    const handlePointerUp = (e: PointerEvent) => {
      const moved = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
      if (moved > 5 || sats.length === 0) return;

      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);

      const hits = raycaster.intersectObject(satMesh, false);
      if (hits.length > 0 && hits[0].instanceId !== undefined && hits[0].instanceId < sats.length) {
        onSelectRef.current(sats[hits[0].instanceId].obj);
      }
    };

    renderer.domElement.addEventListener("pointerdown", handlePointerDown);
    renderer.domElement.addEventListener("pointerup", handlePointerUp);

    const resizeObserver = new ResizeObserver(() => {
      const w = container.clientWidth || window.innerWidth;
      const h = container.clientHeight || window.innerHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    const dummy = new THREE.Object3D();
    let lastOrbitKeyA = "";
    let lastOrbitKeyB = "";
    let lastTcaKey = "";
    let lastTelemetryPush = 0;
    let rafId = 0;

    const animate = (nowMs: number) => {
      rafId = window.requestAnimationFrame(animate);
      const simDate = simTimeRef.current;
      const activeConj = selectedConjRef.current;
      const activeId = selectedIdRef.current;
      const filterSet = visibleIdsRef.current;

      const conjId1 = activeConj?.OBJECT1.OBJECT_DESIGNATOR ?? null;
      const conjId2 = activeConj?.OBJECT2.OBJECT_DESIGNATOR ?? null;

      let selectedSat: PropagatableSat | null = null;
      let selectedTelemetry: LiveTelemetry | null = null;

      for (let i = 0; i < sats.length; i++) {
        const sat = sats[i];
        const nid = sat.obj.NORAD_CAT_ID_STR;
        const state = propagateScenePosition(sat.satrec, simDate);

        const isConj1 = conjId1 !== null && nid === conjId1;
        const isConj2 = conjId2 !== null && nid === conjId2;
        const isSelected = activeId !== null && nid === activeId;
        const isVisible = filterSet === null || filterSet.has(nid) || isConj1 || isConj2 || isSelected;

        if (state) {
          dummy.position.set(state.x, state.y, state.z);
          const scale = isConj1 || isConj2 ? 1.9 : isSelected ? 1.85 : isVisible ? 1.0 : 0.45;
          dummy.scale.setScalar(scale);
          dummy.updateMatrix();
          satMesh.setMatrixAt(i, dummy.matrix);

          const color = isConj1
            ? COLOR_PRIMARY
            : isConj2
              ? COLOR_SECONDARY
              : isSelected
                ? COLOR_SELECTED
                : !isVisible
                  ? COLOR_DIM
                  : sat.obj.STALE_WARNING
                    ? COLOR_STALE
                    : COLOR_FRESH;
          satMesh.setColorAt(i, color);

          if (isSelected) {
            selectedSat = sat;
            selectedTelemetry = state;
          }
        } else {
          dummy.position.set(0, 0, 0);
          dummy.scale.setScalar(0.0001);
          dummy.updateMatrix();
          satMesh.setMatrixAt(i, dummy.matrix);
        }
      }

      if (sats.length > 0) {
        satMesh.instanceMatrix.needsUpdate = true;
        if (satMesh.instanceColor) satMesh.instanceColor.needsUpdate = true;
      }

      // Update orbit ribbons & TCA marker
      const orbitBucket = Math.floor(simDate.getTime() / 30_000);
      const primarySat = conjId1 ? (satById.get(conjId1) ?? null) : selectedSat;
      const secondarySat = conjId2 ? (satById.get(conjId2) ?? null) : null;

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

      // Position TCA marker at exact conjunction TCA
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
        // Subtle pulse on TCA marker
        const pulse = 1.0 + 0.18 * Math.sin(nowMs * 0.005);
        tcaMarker.scale.setScalar(pulse);
      } else if (tcaMarker.visible) {
        tcaMarker.visible = false;
        lastTcaKey = "";
      }

      // Trigger smooth camera fly-to whenever flyNonce increments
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
          const dist = Math.max(focusVec.length() + 1.25, 2.35);
          flyDesiredCamPos = dir.multiplyScalar(dist);
        }
      }

      if (flyDesiredCamPos) {
        camera.position.lerp(flyDesiredCamPos, 0.07);
        if (camera.position.distanceTo(flyDesiredCamPos) < 0.03) {
          flyDesiredCamPos = null;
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
      renderer.domElement.removeEventListener("pointerup", handlePointerUp);
      controls.dispose();
      earthGeo.dispose();
      earthMat.dispose();
      earthTexture.dispose();
      atmoGeo.dispose();
      atmoMat.dispose();
      starGeo.dispose();
      starMat.dispose();
      satGeo.dispose();
      satMat.dispose();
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

  return <div ref={containerRef} className="globe-canvas" aria-label="3D Orbital Globe" />;
}

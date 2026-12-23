import type { ConjunctionCandidate } from "../types";

function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export function downloadCandidateJson(candidate: ConjunctionCandidate): void {
  const id1 = candidate.OBJECT1.OBJECT_DESIGNATOR;
  const id2 = candidate.OBJECT2.OBJECT_DESIGNATOR;
  const stamp = candidate.TCA.replace(/[:.]/g, "").slice(0, 15);
  const blob = new Blob([JSON.stringify(candidate, null, 2) + "\n"], {
    type: "application/json",
  });
  triggerDownload(blob, `orbitguard_${id1}_${id2}_${stamp}.json`);
}

/**
 * Render a clean 1200x630 shareable PNG encounter card on an offscreen canvas.
 */
export function downloadEncounterCardPng(candidate: ConjunctionCandidate): void {
  const width = 1200;
  const height = 630;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  // Dark matte background
  ctx.fillStyle = "#080d17";
  ctx.fillRect(0, 0, width, height);

  // Subtle card frame
  ctx.strokeStyle = "#1e2736";
  ctx.lineWidth = 2;
  ctx.strokeRect(36, 36, width - 72, height - 72);

  // Header
  ctx.fillStyle = "#eef2f6";
  ctx.font = '600 28px "IBM Plex Sans", -apple-system, sans-serif';
  ctx.fillText("OrbitGuard", 72, 98);

  ctx.fillStyle = "#f59e0b";
  ctx.font = '500 16px "IBM Plex Mono", monospace';
  ctx.fillText("NON-OPERATIONAL SGP4 SCREENING CANDIDATE", 248, 96);

  // Pair names
  ctx.fillStyle = "#38bdf8";
  ctx.beginPath();
  ctx.arc(82, 166, 7, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#eef2f6";
  ctx.font = '600 34px "IBM Plex Sans", -apple-system, sans-serif';
  ctx.fillText(
    `${candidate.OBJECT1.OBJECT_NAME}  (#${candidate.OBJECT1.OBJECT_DESIGNATOR})`,
    104,
    178,
  );

  ctx.fillStyle = "#f59e0b";
  ctx.beginPath();
  ctx.arc(82, 224, 7, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#eef2f6";
  ctx.fillText(
    `${candidate.OBJECT2.OBJECT_NAME}  (#${candidate.OBJECT2.OBJECT_DESIGNATOR})`,
    104,
    236,
  );

  // Divider
  ctx.strokeStyle = "#1e2736";
  ctx.beginPath();
  ctx.moveTo(72, 278);
  ctx.lineTo(width - 72, 278);
  ctx.stroke();

  // KPIs
  ctx.fillStyle = "#8896ab";
  ctx.font = '500 18px "IBM Plex Sans", -apple-system, sans-serif';
  ctx.fillText("MISS DISTANCE", 72, 326);
  ctx.fillText("RELATIVE SPEED", 430, 326);
  ctx.fillText("TIME OF CLOSEST APPROACH (UTC)", 760, 326);

  ctx.fillStyle = candidate.MISS_DISTANCE_KM < 1.0 ? "#fb7185" : "#eef2f6";
  ctx.font = '600 52px "IBM Plex Mono", monospace';
  ctx.fillText(`${candidate.MISS_DISTANCE_KM.toFixed(3)} km`, 72, 392);

  ctx.fillStyle = "#eef2f6";
  ctx.fillText(`${candidate.RELATIVE_SPEED_KMS.toFixed(2)} km/s`, 430, 392);

  ctx.font = '500 24px "IBM Plex Mono", monospace';
  ctx.fillText(candidate.TCA.replace("T", " ").slice(0, 19), 760, 384);

  // RIC strip
  const [r, i, c] = candidate.RELATIVE_POSITION_RIC_KM;
  ctx.fillStyle = "#8896ab";
  ctx.font = '500 18px "IBM Plex Sans", -apple-system, sans-serif';
  ctx.fillText("PRIMARY-FRAME RIC OFFSET (KM)", 72, 466);

  ctx.fillStyle = "#a8b3c2";
  ctx.font = '500 22px "IBM Plex Mono", monospace';
  ctx.fillText(
    `R: ${r >= 0 ? "+" : ""}${r.toFixed(3)} km    I: ${i >= 0 ? "+" : ""}${i.toFixed(3)} km    C: ${c >= 0 ? "+" : ""}${c.toFixed(3)} km`,
    72,
    506,
  );

  // Footer
  ctx.fillStyle = "#64748b";
  ctx.font = '400 15px "IBM Plex Mono", monospace';
  ctx.fillText(
    `ackerman23.github.io/OrbitGuard   ·   Public CelesTrak GP (no covariance)   ·   ${candidate.PROPAGATOR}`,
    72,
    568,
  );

  canvas.toBlob((blob) => {
    if (!blob) return;
    const id1 = candidate.OBJECT1.OBJECT_DESIGNATOR;
    const id2 = candidate.OBJECT2.OBJECT_DESIGNATOR;
    const stamp = candidate.TCA.replace(/[:.]/g, "").slice(0, 15);
    triggerDownload(blob, `orbitguard_card_${id1}_${id2}_${stamp}.png`);
  }, "image/png");
}

#!/usr/bin/env node
/**
 * Pillar 4 Live Browser Perf Harness (Playwright + CDP).
 * Measures cold TTI, median & 1%-low FPS, hover-pick latency, and JS heap growth
 * against a running OrbitGuard Web UI (`npm --prefix web run preview`).
 *
 * Usage (requires optional playwright install):
 *   node benchmarks/web_cdp_bench.mjs --url http://127.0.0.1:4173 --duration-s 30
 */

const args = process.argv.slice(2);
const urlIdx = args.indexOf("--url");
const durIdx = args.indexOf("--duration-s");
const targetUrl = urlIdx >= 0 ? args[urlIdx + 1] : "http://127.0.0.1:4173";
const durationSec = durIdx >= 0 ? Number(args[durIdx + 1]) : 15;

async function main() {
  let playwright;
  try {
    playwright = await import("playwright");
  } catch {
    console.error("Playwright not installed. Run `npm install -D playwright` to run CDP soak.");
    process.exit(2);
  }

  const browser = await playwright.chromium.launch({ headless: true });
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await context.newPage();
  const cdp = await context.newCDPSession(page);
  await cdp.send("Performance.enable");

  const t0 = performance.now();
  await page.goto(targetUrl, { waitUntil: "networkidle" });
  const ttiMs = performance.now() - t0;

  const heapStart = (await cdp.send("Performance.getMetrics")).metrics.find(
    (m) => m.name === "JSHeapUsedSize",
  )?.value;

  // Sample frame deltas over durationSec
  const frameDeltas = await page.evaluate(
    (ms) =>
      new Promise((resolve) => {
        const deltas = [];
        let last = performance.now();
        const end = last + ms;
        function step(now) {
          deltas.push(now - last);
          last = now;
          if (now < end) requestAnimationFrame(step);
          else resolve(deltas);
        }
        requestAnimationFrame(step);
      }),
    durationSec * 1000,
  );

  // Measure hover picking latency
  const pickTimes = [];
  for (let i = 0; i < 10; i++) {
    const p0 = performance.now();
    await page.mouse.move(720 + i * 5, 450 + i * 3);
    pickTimes.push(performance.now() - p0);
  }

  const heapEnd = (await cdp.send("Performance.getMetrics")).metrics.find(
    (m) => m.name === "JSHeapUsedSize",
  )?.value;

  const fps = frameDeltas.map((d) => 1000 / Math.max(d, 0.1)).sort((a, b) => a - b);
  const medianFps = fps[Math.floor(fps.length / 2)] ?? 0;
  const low1PctFps = fps[Math.floor(fps.length * 0.01)] ?? 0;
  const heapDriftPct = heapStart ? ((heapEnd - heapStart) / heapStart) * 100 : 0;

  console.log(
    JSON.stringify(
      {
        targetUrl,
        durationSec,
        ttiMs: Number(ttiMs.toFixed(1)),
        medianFps: Number(medianFps.toFixed(1)),
        low1PctFps: Number(low1PctFps.toFixed(1)),
        medianPickMs: Number(pickTimes.sort((a, b) => a - b)[5].toFixed(2)),
        heapDriftPct: Number(heapDriftPct.toFixed(2)),
      },
      null,
      2,
    ),
  );
  await browser.close();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

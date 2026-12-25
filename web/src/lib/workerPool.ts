/**
 * Singleton shared SGP4 Web Worker pool.
 * Consolidates fleet propagation, orbit-track sampling, custom TLE screening, and
 * watchlist screening onto a single long-lived Worker instead of spawning duplicates.
 */

type WorkerMessageListener = (data: Record<string, unknown>) => void;

let sharedWorker: Worker | null = null;
const listeners = new Set<WorkerMessageListener>();

export function getSharedSgp4Worker(): Worker | null {
  if (sharedWorker) return sharedWorker;
  if (typeof Worker === "undefined") return null;
  try {
    const w = new Worker(new URL("../workers/sgp4Worker.ts", import.meta.url), {
      type: "module",
    });
    w.onmessage = (event: MessageEvent) => {
      const payload = event.data as Record<string, unknown>;
      for (const listener of listeners) {
        listener(payload);
      }
    };
    sharedWorker = w;
    return sharedWorker;
  } catch {
    return null;
  }
}

export function subscribeSgp4Worker(listener: WorkerMessageListener): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

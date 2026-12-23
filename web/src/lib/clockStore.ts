import { useEffect, useState } from "react";

type ClockListener = () => void;

export class SimClockStore {
  public current: Date;
  private listeners = new Set<ClockListener>();

  constructor(initial: Date = new Date()) {
    this.current = initial;
  }

  public set(date: Date, emit = true): void {
    this.current = date;
    if (emit) this.notify();
  }

  public notify(): void {
    for (const fn of this.listeners) {
      fn();
    }
  }

  public subscribe(listener: ClockListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }
}

export function useSimClock(store: SimClockStore): Date {
  const [date, setDate] = useState<Date>(() => store.current);

  useEffect(() => {
    setDate(store.current);
    return store.subscribe(() => {
      setDate(new Date(store.current.getTime()));
    });
  }, [store]);

  return date;
}

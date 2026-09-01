import type { NetElement } from './types';

export interface NetEntry {
  net: NetElement | null;
  skip: string | null;
}

export const NET_CACHE_CAP = 8;

export class NetCache {
  private entries = new Map<string, NetEntry>();

  has(element: string): boolean {
    return this.entries.has(element);
  }

  read(element: string): NetEntry | undefined {
    const entry = this.entries.get(element);
    if (entry === undefined) return undefined;
    this.entries.delete(element);
    this.entries.set(element, entry);
    return entry;
  }

  peek(element: string): NetEntry | undefined {
    return this.entries.get(element);
  }

  write(element: string, entry: NetEntry): void {
    this.entries.delete(element);
    this.entries.set(element, entry);
  }

  retain(selected: string[], cap: number = NET_CACHE_CAP): void {
    const keep = new Set(selected);
    for (const element of keep) {
      const entry = this.entries.get(element);
      if (entry !== undefined) {
        this.entries.delete(element);
        this.entries.set(element, entry);
      }
    }
    const spare = Math.max(0, cap - keep.size);
    const unselected = [...this.entries.keys()].filter((el) => !keep.has(el));
    const drop = unselected.slice(0, Math.max(0, unselected.length - spare));
    for (const element of drop) this.entries.delete(element);
  }
}

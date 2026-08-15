import type { Comparison } from '../src/index.js';

export interface NaiveFit {
  readonly items: readonly string[];
  readonly strengths: readonly number[];
  readonly iterations: number;
  readonly movement: number;
  readonly converged: boolean;
  strengthOf(item: string): number;
}

export interface NaiveOptions {
  readonly maxIterations?: number;
  /** Stopping rule on how far the log strengths moved, which is the bug. */
  readonly tolerance?: number;
}

/**
 * The implementation this package exists to replace.
 *
 * Hunter's MM iteration for Bradley-Terry, ties split half and half, geometric
 * mean normalisation, and the convergence test everyone writes first: stop when
 * the parameters stop moving. There is nothing wrong with the arithmetic. What
 * is wrong is that "stopped moving" and "reached a maximum" are different
 * statements, and on a separated dataset only the first one is true.
 */
export function naiveBradleyTerry(comparisons: readonly Comparison[], options: NaiveOptions = {}): NaiveFit {
  const maxIterations = options.maxIterations ?? 100_000;
  const tolerance = options.tolerance ?? 1e-4;

  const items: string[] = [];
  const index = new Map<string, number>();
  const intern = (name: string): number => {
    let at = index.get(name);
    if (at === undefined) {
      at = items.length;
      items.push(name);
      index.set(name, at);
    }
    return at;
  };

  const wins: number[] = [];
  const totals = new Map<string, number>();
  for (const c of comparisons) {
    const ia = intern(c.a);
    const ib = intern(c.b);
    while (wins.length < items.length) wins.push(0);
    const count = c.count ?? 1;
    if (c.outcome === 'a') wins[ia] = wins[ia]! + count;
    else if (c.outcome === 'b') wins[ib] = wins[ib]! + count;
    else {
      wins[ia] = wins[ia]! + count / 2;
      wins[ib] = wins[ib]! + count / 2;
    }
    const key = ia < ib ? `${ia}:${ib}` : `${ib}:${ia}`;
    totals.set(key, (totals.get(key) ?? 0) + count);
  }
  while (wins.length < items.length) wins.push(0);

  const p = items.map(() => 1);
  let iterations = 0;
  let movement = Number.POSITIVE_INFINITY;

  for (; iterations < maxIterations; iterations++) {
    const next = p.slice();
    for (let i = 0; i < items.length; i++) {
      let denominator = 0;
      for (let j = 0; j < items.length; j++) {
        if (i === j) continue;
        const key = i < j ? `${i}:${j}` : `${j}:${i}`;
        const total = totals.get(key) ?? 0;
        if (total > 0) denominator += total / (p[i]! + p[j]!);
      }
      next[i] = denominator > 0 ? wins[i]! / denominator : p[i]!;
    }
    const floor = 1e-300;
    const logMean = next.reduce((sum, v) => sum + Math.log(Math.max(v, floor)), 0) / items.length;
    const scale = Math.exp(logMean);
    for (let i = 0; i < items.length; i++) next[i] = next[i]! / scale;

    movement = 0;
    for (let i = 0; i < items.length; i++) {
      const step = Math.abs(Math.log(Math.max(next[i]!, floor)) - Math.log(Math.max(p[i]!, floor)));
      if (step > movement) movement = step;
      p[i] = next[i]!;
    }
    if (movement < tolerance) break;
  }

  const strengths = p.map((v) => Math.log(Math.max(v, 1e-300)));
  return {
    items,
    strengths,
    iterations,
    movement,
    converged: movement < tolerance,
    strengthOf(item: string): number {
      const at = index.get(item);
      if (at === undefined) throw new Error(`unknown item ${item}`);
      return strengths[at]!;
    },
  };
}

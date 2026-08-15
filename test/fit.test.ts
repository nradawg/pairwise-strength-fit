import { describe, expect, it } from 'vitest';
import { ConvergenceError, fit, winProbability } from '../src/index.js';
import type { Comparison } from '../src/index.js';

function times(a: string, b: string, outcome: 'a' | 'b' | 'tie', count: number): Comparison {
  return { a, b, outcome, count };
}

const roundRobin: Comparison[] = [
  times('anvil', 'birch', 'a', 7),
  times('anvil', 'birch', 'b', 3),
  times('birch', 'cedar', 'a', 6),
  times('birch', 'cedar', 'b', 4),
  times('anvil', 'cedar', 'a', 8),
  times('anvil', 'cedar', 'b', 2),
];

describe('closed forms', () => {
  it('recovers the log odds exactly for a single pair', () => {
    const result = fit([times('anvil', 'birch', 'a', 7), times('anvil', 'birch', 'b', 3)]);
    const gap = result.items[0]!.strength - result.items[1]!.strength;
    expect(gap).toBeCloseTo(Math.log(7 / 3), 12);
  });

  it('recovers the binomial logit standard error for a single pair', () => {
    const result = fit([times('anvil', 'birch', 'a', 7), times('anvil', 'birch', 'b', 3)]);
    expect(result.stdErrorOfDifference('anvil', 'birch')!).toBeCloseTo(Math.sqrt(1 / 7 + 1 / 3), 6);
  });

  it('recovers the saturated log likelihood for a single pair', () => {
    const result = fit([times('anvil', 'birch', 'a', 7), times('anvil', 'birch', 'b', 3)]);
    expect(result.logLikelihood).toBeCloseTo(7 * Math.log(0.7) + 3 * Math.log(0.3), 10);
  });

  it('recovers the observed rate as the model win probability for a single pair', () => {
    const result = fit([times('anvil', 'birch', 'a', 7), times('anvil', 'birch', 'b', 3)]);
    const probability = winProbability(result, 'anvil', 'birch');
    expect(probability.a).toBeCloseTo(0.7, 12);
    expect(probability.b).toBeCloseTo(0.3, 12);
    expect(probability.tie).toBe(0);
  });

  it('gives every item the same strength in a balanced round robin', () => {
    const balanced: Comparison[] = [
      times('anvil', 'birch', 'a', 5),
      times('anvil', 'birch', 'b', 5),
      times('birch', 'cedar', 'a', 5),
      times('birch', 'cedar', 'b', 5),
      times('anvil', 'cedar', 'a', 5),
      times('anvil', 'cedar', 'b', 5),
    ];
    for (const entry of fit(balanced).items) expect(entry.strength).toBeCloseTo(0, 12);
  });
});

describe('the fitted point', () => {
  it('centres the strengths on zero', () => {
    const total = fit(roundRobin).items.reduce((sum, entry) => sum + entry.strength, 0);
    expect(total).toBeCloseTo(0, 10);
  });

  it('leaves a residual below the tolerance', () => {
    const result = fit(roundRobin, { tolerance: 1e-11 });
    expect(result.residual).toBeLessThanOrEqual(1e-11);
  });

  it('orders the output by strength, strongest first', () => {
    const result = fit(roundRobin);
    expect(result.items.map((entry) => entry.item)).toEqual(['anvil', 'birch', 'cedar']);
    for (let k = 1; k < result.items.length; k++) {
      expect(result.items[k - 1]!.strength).toBeGreaterThanOrEqual(result.items[k]!.strength);
    }
  });

  it('numbers the ranks from one', () => {
    expect(fit(roundRobin).items.map((entry) => entry.rank)).toEqual([1, 2, 3]);
  });

  it('puts everything in one component when the graph is strongly connected', () => {
    const result = fit(roundRobin);
    expect(result.components).toHaveLength(1);
    expect(result.incomparableComponents).toEqual([]);
    for (const entry of result.items) expect(entry.component).toBe(0);
  });

  it('rises for an item that is given more wins', () => {
    const before = fit(roundRobin);
    const after = fit([...roundRobin, times('cedar', 'anvil', 'a', 6)]);
    const cedarBefore = before.items.find((entry) => entry.item === 'cedar')!.strength;
    const cedarAfter = after.items.find((entry) => entry.item === 'cedar')!.strength;
    expect(cedarAfter).toBeGreaterThan(cedarBefore);
  });

  it('reports the observed win, loss and tie counts untouched', () => {
    const result = fit([...roundRobin, times('anvil', 'birch', 'tie', 2)]);
    const anvil = result.items.find((entry) => entry.item === 'anvil')!;
    expect(anvil.wins).toBe(15);
    expect(anvil.losses).toBe(5);
    expect(anvil.ties).toBe(2);
  });
});

describe('input handling', () => {
  it('treats a count as identical to that many repeated entries', () => {
    const expanded: Comparison[] = [];
    for (const entry of roundRobin) {
      for (let k = 0; k < (entry.count ?? 1); k++) expanded.push({ a: entry.a, b: entry.b, outcome: entry.outcome });
    }
    const aggregated = fit(roundRobin);
    const repeated = fit(expanded);
    for (const entry of aggregated.items) {
      const other = repeated.items.find((candidate) => candidate.item === entry.item)!;
      expect(other.strength).toBeCloseTo(entry.strength, 10);
    }
  });

  it('does not depend on the order the comparisons arrive in', () => {
    const shuffled = [...roundRobin].reverse();
    const original = fit(roundRobin);
    const reordered = fit(shuffled);
    for (const entry of original.items) {
      const other = reordered.items.find((candidate) => candidate.item === entry.item)!;
      expect(other.strength).toBeCloseTo(entry.strength, 10);
    }
  });

  it('merges the two orientations of the same pair', () => {
    const result = fit([
      times('anvil', 'birch', 'a', 7),
      times('birch', 'anvil', 'a', 3),
      times('birch', 'cedar', 'a', 6),
      times('cedar', 'birch', 'a', 4),
      times('anvil', 'cedar', 'a', 8),
      times('cedar', 'anvil', 'a', 2),
    ]);
    const reference = fit(roundRobin);
    for (const entry of reference.items) {
      const other = result.items.find((candidate) => candidate.item === entry.item)!;
      expect(other.strength).toBeCloseTo(entry.strength, 10);
    }
  });

  it('produces the same numbers on repeated runs', () => {
    const first = fit(roundRobin);
    const second = fit(roundRobin);
    expect(second.items.map((entry) => entry.strength)).toEqual(first.items.map((entry) => entry.strength));
  });
});

describe('the iteration budget', () => {
  it('refuses rather than returning whatever the last iterate was', () => {
    expect(() => fit(roundRobin, { maxIterations: 1, tolerance: 1e-14 })).toThrow(ConvergenceError);
  });

  it('carries the achieved residual and the tolerance on the error', () => {
    try {
      fit(roundRobin, { maxIterations: 1, tolerance: 1e-14 });
      expect.unreachable('fit should have refused');
    } catch (error) {
      expect(error).toBeInstanceOf(ConvergenceError);
      const failure = error as ConvergenceError;
      expect(failure.tolerance).toBe(1e-14);
      expect(failure.residual).toBeGreaterThan(1e-14);
      expect(failure.iterations).toBe(1);
    }
  });

  it('explains that the residual is a derivative and not a step size', () => {
    try {
      fit(roundRobin, { maxIterations: 1, tolerance: 1e-14 });
      expect.unreachable('fit should have refused');
    } catch (error) {
      expect((error as ConvergenceError).message).toContain('derivative of the log likelihood');
      expect((error as ConvergenceError).message).toContain('how far the parameters moved');
    }
  });

  it('reports how many iterations it actually used', () => {
    const result = fit(roundRobin);
    expect(result.iterations).toBeGreaterThan(0);
    expect(result.iterations).toBeLessThan(50);
  });
});

describe('a larger tournament', () => {
  const names = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l'];
  const truth = names.map((_unused, k) => (names.length - k) * 0.3);
  const data: Comparison[] = [];
  let seed = 1_234_567;
  const random = (): number => {
    seed = (seed * 1_103_515_245 + 12_345) % 2_147_483_648;
    return seed / 2_147_483_648;
  };
  for (let i = 0; i < names.length; i++) {
    for (let j = i + 1; j < names.length; j++) {
      for (let game = 0; game < 40; game++) {
        const chance = 1 / (1 + Math.exp(-(truth[i]! - truth[j]!)));
        data.push({ a: names[i]!, b: names[j]!, outcome: random() < chance ? 'a' : 'b' });
      }
    }
  }

  it('converges', () => {
    const result = fit(data);
    expect(result.residual).toBeLessThanOrEqual(1e-10);
  });

  it('recovers the generating order at the top and the bottom', () => {
    const result = fit(data);
    expect(result.items[0]!.item).toBe('a');
    expect(result.items[names.length - 1]!.item).toBe('l');
  });

  it('recovers the generating strengths up to the common shift', () => {
    const result = fit(data);
    const centred = truth.map((value) => value - truth.reduce((s, v) => s + v, 0) / truth.length);
    for (const entry of result.items) {
      const expected = centred[names.indexOf(entry.item)]!;
      expect(Math.abs(entry.strength - expected)).toBeLessThan(0.4);
    }
  });
});

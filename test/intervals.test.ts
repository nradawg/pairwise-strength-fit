import { describe, expect, it } from 'vitest';
import { fit, NotComparableError } from '../src/index.js';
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

/** The same shape with a hundred times the evidence. */
const heavy: Comparison[] = roundRobin.map((entry) => ({ ...entry, count: (entry.count ?? 1) * 100 }));

describe('strength intervals', () => {
  it('brackets the point estimate', () => {
    for (const entry of fit(roundRobin).items) {
      expect(entry.interval![0]).toBeLessThan(entry.strength);
      expect(entry.interval![1]).toBeGreaterThan(entry.strength);
    }
  });

  it('is the standard error scaled by the normal quantile', () => {
    for (const entry of fit(roundRobin).items) {
      const halfWidth = (entry.interval![1] - entry.interval![0]) / 2;
      expect(halfWidth).toBeCloseTo(1.959_963_985 * entry.stdError!, 6);
    }
  });

  it('widens as the requested coverage rises', () => {
    const narrow = fit(roundRobin, { confidenceLevel: 0.9 }).items[0]!;
    const wide = fit(roundRobin, { confidenceLevel: 0.99 }).items[0]!;
    expect(wide.interval![1] - wide.interval![0]).toBeGreaterThan(narrow.interval![1] - narrow.interval![0]);
  });

  it('narrows as evidence accumulates', () => {
    const light = fit(roundRobin).items[0]!.stdError!;
    const dense = fit(heavy).items[0]!.stdError!;
    expect(dense).toBeLessThan(light / 5);
  });

  it('is not touched by the rank multiplicity adjustment', () => {
    const plain = fit(roundRobin).items[0]!;
    const adjusted = fit(roundRobin, { rankAdjustment: 'bonferroni' }).items[0]!;
    expect(adjusted.interval![0]).toBeCloseTo(plain.interval![0], 12);
    expect(adjusted.interval![1]).toBeCloseTo(plain.interval![1], 12);
  });
});

describe('standard error of a difference', () => {
  it('is symmetric in its arguments', () => {
    const result = fit(roundRobin);
    expect(result.stdErrorOfDifference('anvil', 'cedar')).toBeCloseTo(
      result.stdErrorOfDifference('cedar', 'anvil')!,
      12,
    );
  });

  it('is zero for an item against itself', () => {
    expect(fit(roundRobin).stdErrorOfDifference('anvil', 'anvil')).toBeCloseTo(0, 10);
  });

  it('never exceeds the sum of the two individual standard errors', () => {
    const result = fit(roundRobin);
    for (const left of result.items) {
      for (const right of result.items) {
        const combined = result.stdErrorOfDifference(left.item, right.item)!;
        expect(combined).toBeLessThanOrEqual(left.stdError! + right.stdError! + 1e-9);
      }
    }
  });

  it('refuses an item that is not in the fit', () => {
    expect(() => fit(roundRobin).stdErrorOfDifference('anvil', 'dogwood')).toThrow(NotComparableError);
  });

  it('says that names are matched exactly', () => {
    try {
      fit(roundRobin).stdErrorOfDifference('anvil', 'Anvil');
      expect.unreachable('the lookup should have refused');
    } catch (error) {
      expect((error as NotComparableError).message).toContain('never trimmed or case folded');
    }
  });
});

describe('rank intervals', () => {
  it('always contains the reported rank', () => {
    for (const entry of fit(roundRobin).items) {
      expect(entry.rankInterval[0]).toBeLessThanOrEqual(entry.rank);
      expect(entry.rankInterval[1]).toBeGreaterThanOrEqual(entry.rank);
    }
  });

  it('is wide when three items and sixty games cannot separate them', () => {
    const result = fit(roundRobin);
    expect(result.items.find((entry) => entry.item === 'birch')!.rankInterval).toEqual([1, 3]);
  });

  it('collapses to a point once the evidence is overwhelming', () => {
    const result = fit(heavy);
    expect(result.items.map((entry) => entry.rankInterval)).toEqual([
      [1, 1],
      [2, 2],
      [3, 3],
    ]);
  });

  it('never narrows under the Bonferroni adjustment', () => {
    const plain = fit(roundRobin);
    const adjusted = fit(roundRobin, { rankAdjustment: 'bonferroni' });
    for (const entry of plain.items) {
      const other = adjusted.items.find((candidate) => candidate.item === entry.item)!;
      expect(other.rankInterval[0]).toBeLessThanOrEqual(entry.rankInterval[0]);
      expect(other.rankInterval[1]).toBeGreaterThanOrEqual(entry.rankInterval[1]);
    }
  });

  it('actually widens under Bonferroni on a borderline dataset', () => {
    // Six times the round robin is just enough evidence to settle all three
    // pairs at the unadjusted level and not enough to settle them once the
    // level is spread across the three pairwise tests.
    const borderline = roundRobin.map((entry) => ({ ...entry, count: (entry.count ?? 1) * 6 }));
    expect(fit(borderline).items.map((entry) => entry.rankInterval)).toEqual([
      [1, 1],
      [2, 2],
      [3, 3],
    ]);
    expect(fit(borderline, { rankAdjustment: 'bonferroni' }).items.map((entry) => entry.rankInterval)).toEqual([
      [1, 1],
      [2, 3],
      [2, 3],
    ]);
  });

  it('widens as the requested coverage rises', () => {
    const width = (level: number) =>
      fit(roundRobin, { confidenceLevel: level }).items.reduce(
        (sum, entry) => sum + (entry.rankInterval[1] - entry.rankInterval[0]),
        0,
      );
    expect(width(0.5)).toBe(0);
    expect(width(0.9)).toBe(4);
    expect(width(0.99)).toBe(6);
  });

  it('spans the whole field when no pair is distinguishable', () => {
    const flat: Comparison[] = [
      times('anvil', 'birch', 'a', 5),
      times('anvil', 'birch', 'b', 5),
      times('birch', 'cedar', 'a', 5),
      times('birch', 'cedar', 'b', 5),
      times('anvil', 'cedar', 'a', 5),
      times('anvil', 'cedar', 'b', 5),
    ];
    for (const entry of fit(flat).items) expect(entry.rankInterval).toEqual([1, 3]);
  });
});

describe('items whose position is fixed rather than estimated', () => {
  it('reports no standard error for an item alone in its component', () => {
    const separated: Comparison[] = [
      times('anvil', 'birch', 'a', 5),
      times('anvil', 'cedar', 'a', 5),
      times('birch', 'cedar', 'a', 3),
      times('birch', 'cedar', 'b', 3),
    ];
    const anvil = fit(separated, { onSeparation: 'partition' }).items.find((entry) => entry.item === 'anvil')!;
    expect(anvil.stdError).toBeNull();
    expect(anvil.interval).toBeNull();
    expect(anvil.strength).toBe(0);
  });

  it('still reports standard errors for the items that were estimated', () => {
    const separated: Comparison[] = [
      times('anvil', 'birch', 'a', 5),
      times('anvil', 'cedar', 'a', 5),
      times('birch', 'cedar', 'a', 8),
      times('birch', 'cedar', 'b', 4),
    ];
    const birch = fit(separated, { onSeparation: 'partition' }).items.find((entry) => entry.item === 'birch')!;
    expect(birch.stdError).toBeGreaterThan(0);
    expect(birch.interval).not.toBeNull();
  });
});

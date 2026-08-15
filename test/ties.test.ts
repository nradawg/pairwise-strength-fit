import { describe, expect, it } from 'vitest';
import { analyzeComparisons, fit, TieParameterError, winProbability } from '../src/index.js';
import type { Comparison } from '../src/index.js';

function times(a: string, b: string, outcome: 'a' | 'b' | 'tie', count: number): Comparison {
  return { a, b, outcome, count };
}

/** Perfectly symmetric, so the strengths are all zero and the tie parameter is a closed form. */
const symmetric: Comparison[] = [
  times('anvil', 'birch', 'a', 3),
  times('anvil', 'birch', 'b', 3),
  times('anvil', 'birch', 'tie', 4),
  times('birch', 'cedar', 'a', 3),
  times('birch', 'cedar', 'b', 3),
  times('birch', 'cedar', 'tie', 4),
  times('anvil', 'cedar', 'a', 3),
  times('anvil', 'cedar', 'b', 3),
  times('anvil', 'cedar', 'tie', 4),
];

const lopsided: Comparison[] = [
  times('anvil', 'birch', 'a', 5),
  times('anvil', 'birch', 'b', 2),
  times('anvil', 'birch', 'tie', 3),
  times('birch', 'cedar', 'a', 4),
  times('birch', 'cedar', 'b', 3),
  times('birch', 'cedar', 'tie', 3),
  times('anvil', 'cedar', 'a', 6),
  times('anvil', 'cedar', 'b', 1),
  times('anvil', 'cedar', 'tie', 3),
];

describe('the Davidson tie parameter', () => {
  it('matches the closed form on a symmetric design', () => {
    // With all strengths equal, the modelled tie rate is nu / (2 + nu), so a
    // tie rate of 0.4 has to come back as nu = 4/3.
    const result = fit(symmetric);
    expect(result.tieParameter).toBeCloseTo(4 / 3, 9);
    for (const entry of result.items) expect(entry.strength).toBeCloseTo(0, 10);
  });

  it('is positive whenever ties are present', () => {
    expect(fit(lopsided).tieParameter!).toBeGreaterThan(0);
  });

  it('is not at the boundary when ties are present', () => {
    expect(fit(lopsided).tieParameterAtBoundary).toBe(false);
  });

  it('sits at zero and is flagged when the data contain no ties', () => {
    const result = fit([
      times('anvil', 'birch', 'a', 5),
      times('anvil', 'birch', 'b', 3),
      times('birch', 'cedar', 'a', 5),
      times('birch', 'cedar', 'b', 3),
      times('anvil', 'cedar', 'a', 5),
      times('anvil', 'cedar', 'b', 3),
    ]);
    expect(result.tieParameter).toBe(0);
    expect(result.tieParameterAtBoundary).toBe(true);
  });

  it('feeds a real tie probability into the pairwise prediction', () => {
    const result = fit(lopsided);
    const probability = winProbability(result, 'anvil', 'birch');
    expect(probability.tie).toBeGreaterThan(0.1);
    expect(probability.a + probability.b + probability.tie).toBeCloseTo(1, 12);
  });
});

describe('a dataset where nothing is ever decided', () => {
  const allTies: Comparison[] = [
    times('anvil', 'birch', 'tie', 4),
    times('birch', 'cedar', 'tie', 4),
    times('anvil', 'cedar', 'tie', 4),
  ];

  it('is refused under the Davidson model', () => {
    expect(() => fit(allTies)).toThrow(TieParameterError);
  });

  it('explains that it is the tie parameter and not the strengths that diverge', () => {
    try {
      fit(allTies);
      expect.unreachable('fit should have refused');
    } catch (error) {
      const failure = error as TieParameterError;
      expect(failure.message).toContain('The strengths themselves are fine and all equal');
      expect(failure.tieCount).toBe(12);
      expect(failure.comparisonCount).toBe(12);
    }
  });

  it('is not a connectivity problem, so the graph report is happy with it', () => {
    expect(analyzeComparisons(allTies).estimateExists).toBe(true);
  });

  it('fits under the split policy, which the error suggests', () => {
    const result = fit(allTies, { ties: 'split' });
    for (const entry of result.items) expect(entry.strength).toBeCloseTo(0, 12);
  });

  it('is caught inside a component after partitioning', () => {
    // anvil and birch only ever tied each other, and cedar beat both, so
    // partitioning leaves the anvil-birch component holding nothing but ties.
    const data: Comparison[] = [
      times('anvil', 'birch', 'tie', 3),
      times('cedar', 'anvil', 'a', 2),
      times('cedar', 'birch', 'a', 2),
    ];
    try {
      fit(data, { onSeparation: 'partition' });
      expect.unreachable('fit should have refused');
    } catch (error) {
      expect(error).toBeInstanceOf(TieParameterError);
      expect((error as TieParameterError).message).toContain('crossing between components were set aside');
    }
  });
});

describe('tie policies', () => {
  it('reports no tie parameter under split, because the model has none', () => {
    const result = fit(lopsided, { ties: 'split' });
    expect(result.tieParameter).toBeNull();
    expect(result.tieParameterAtBoundary).toBe(false);
  });

  it('reports no tie parameter under drop either', () => {
    expect(fit(lopsided, { ties: 'drop' }).tieParameter).toBeNull();
  });

  it('quotes a zero tie probability under split', () => {
    const probability = winProbability(fit(lopsided, { ties: 'split' }), 'anvil', 'birch');
    expect(probability.tie).toBe(0);
    expect(probability.a + probability.b).toBeCloseTo(1, 12);
  });

  it('removes dropped ties from the comparison count', () => {
    const kept = analyzeComparisons(lopsided);
    const dropped = analyzeComparisons(lopsided, { ties: 'drop' });
    expect(kept.comparisonCount).toBe(30);
    expect(dropped.comparisonCount).toBe(21);
    expect(dropped.discardedTieCount).toBe(9);
    expect(kept.discardedTieCount).toBe(0);
  });

  it('reports the observed tie count regardless of the policy', () => {
    for (const policy of ['davidson', 'split', 'drop'] as const) {
      expect(analyzeComparisons(lopsided, { ties: policy }).tieCount).toBe(9);
    }
  });

  it('keeps the observed per item counts intact under every policy', () => {
    for (const policy of ['davidson', 'split', 'drop'] as const) {
      const anvil = fit(lopsided, { ties: policy }).items.find((entry) => entry.item === 'anvil')!;
      expect(anvil.wins).toBe(11);
      expect(anvil.losses).toBe(3);
      expect(anvil.ties).toBe(6);
    }
  });

  it('gives different strengths for the three policies, since they are different models', () => {
    const davidson = fit(lopsided).items.find((entry) => entry.item === 'anvil')!.strength;
    const split = fit(lopsided, { ties: 'split' }).items.find((entry) => entry.item === 'anvil')!.strength;
    const drop = fit(lopsided, { ties: 'drop' }).items.find((entry) => entry.item === 'anvil')!.strength;
    expect(davidson).not.toBeCloseTo(split, 3);
    expect(split).not.toBeCloseTo(drop, 3);
  });

  it('agrees across policies when there are no ties to disagree about', () => {
    const decisive: Comparison[] = [
      times('anvil', 'birch', 'a', 7),
      times('anvil', 'birch', 'b', 3),
      times('birch', 'cedar', 'a', 6),
      times('birch', 'cedar', 'b', 4),
      times('anvil', 'cedar', 'a', 8),
      times('anvil', 'cedar', 'b', 2),
    ];
    const davidson = fit(decisive).items.map((entry) => entry.strength);
    const split = fit(decisive, { ties: 'split' }).items.map((entry) => entry.strength);
    for (let k = 0; k < davidson.length; k++) expect(split[k]!).toBeCloseTo(davidson[k]!, 10);
  });
});

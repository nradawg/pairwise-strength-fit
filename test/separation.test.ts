import { describe, expect, it } from 'vitest';
import { analyzeComparisons, fit, SeparationError, winProbability } from '../src/index.js';
import type { Comparison } from '../src/index.js';
import { naiveBradleyTerry } from './naive.js';

function times(a: string, b: string, outcome: 'a' | 'b' | 'tie', count: number): Comparison {
  return { a, b, outcome, count };
}

/** One item never loses. The classic complete separation shape. */
const undefeatedTop: Comparison[] = [
  times('anvil', 'birch', 'a', 5),
  times('anvil', 'cedar', 'a', 5),
  times('birch', 'cedar', 'a', 3),
  times('birch', 'cedar', 'b', 3),
];

/** Two clusters, each internally sound, that never met. */
const twoClusters: Comparison[] = [
  times('anvil', 'birch', 'a', 5),
  times('anvil', 'birch', 'b', 3),
  times('cedar', 'delta', 'a', 9),
  times('cedar', 'delta', 'b', 1),
];

/** No single item is undefeated, but one pair beat the other pair every time. */
const dominatingPair: Comparison[] = [
  times('anvil', 'birch', 'a', 2),
  times('anvil', 'birch', 'b', 2),
  times('cedar', 'delta', 'a', 2),
  times('cedar', 'delta', 'b', 2),
  times('anvil', 'cedar', 'a', 3),
  times('birch', 'delta', 'a', 3),
];

describe('what the naive fit does with these inputs', () => {
  it('reports convergence on complete separation and returns a large finite strength', () => {
    const loose = naiveBradleyTerry(undefeatedTop, { tolerance: 1e-4 });
    expect(loose.converged).toBe(true);
    expect(Number.isFinite(loose.strengthOf('anvil'))).toBe(true);
    expect(loose.strengthOf('anvil')).toBeGreaterThan(3);
  });

  it('returns a different large finite strength when only the stopping rule changes', () => {
    const loose = naiveBradleyTerry(undefeatedTop, { tolerance: 1e-3 });
    const tight = naiveBradleyTerry(undefeatedTop, { tolerance: 1e-5 });
    expect(loose.converged).toBe(true);
    expect(tight.converged).toBe(true);
    // Both runs "converged" on the same data and disagree by more than a whole
    // log unit, because the number is a property of the tolerance rather than
    // of the tournament.
    expect(tight.strengthOf('anvil') - loose.strengthOf('anvil')).toBeGreaterThan(1);
  });

  it('reports convergence immediately on a disconnected graph', () => {
    const naive = naiveBradleyTerry(twoClusters, { tolerance: 1e-8 });
    expect(naive.converged).toBe(true);
    expect(naive.movement).toBeLessThan(1e-12);
  });

  it('invents a cross cluster ordering that the data cannot support', () => {
    const naive = naiveBradleyTerry(twoClusters, { tolerance: 1e-8 });
    // cedar never played anvil. The only reason cedar comes out on top is that
    // the geometric mean normalisation put two unrelated blocks on one scale.
    expect(naive.strengthOf('cedar')).toBeGreaterThan(naive.strengthOf('anvil'));
  });

  it('is not rescued by a gradient check on the disconnected graph', () => {
    // Worth stating plainly: the disconnected fit really is at a maximum of the
    // likelihood, just not a unique one, so no residual test can catch it. Only
    // the structure of the graph can.
    const naive = naiveBradleyTerry(twoClusters, { tolerance: 1e-12, maxIterations: 200 });
    expect(naive.movement).toBeLessThan(1e-12);
  });

  it('drives a dominating pair off to infinity while looking well behaved', () => {
    const naive = naiveBradleyTerry(dominatingPair, { tolerance: 1e-4 });
    expect(naive.converged).toBe(true);
    expect(naive.strengthOf('anvil')).toBeGreaterThan(3);
    expect(naive.strengthOf('cedar')).toBeLessThan(-3);
  });
});

describe('complete separation', () => {
  it('refuses to fit', () => {
    expect(() => fit(undefeatedTop)).toThrow(SeparationError);
  });

  it('classifies the failure as complete', () => {
    const report = analyzeComparisons(undefeatedTop).separation;
    expect(report?.kind).toBe('complete');
  });

  it('names the undefeated item', () => {
    const report = analyzeComparisons(undefeatedTop).separation;
    expect(report?.undefeated).toEqual(['anvil']);
  });

  it('reports the winless item when the bottom is the problem', () => {
    const data: Comparison[] = [
      times('anvil', 'birch', 'a', 4),
      times('anvil', 'birch', 'b', 4),
      times('anvil', 'cedar', 'a', 3),
      times('birch', 'cedar', 'a', 3),
    ];
    const report = analyzeComparisons(data).separation;
    expect(report?.winless).toEqual(['cedar']);
    expect(report?.undefeated).toEqual([]);
  });

  it('carries a witnessing partition where every crossing result went one way', () => {
    const report = analyzeComparisons(undefeatedTop).separation;
    expect(report?.witness?.above).toEqual(['anvil']);
    expect(report?.witness?.below).toEqual(['birch', 'cedar']);
  });

  it('says that a loop does not fail on this input, it just stops', () => {
    const report = analyzeComparisons(undefeatedTop).separation;
    expect(report?.explanation).toContain('does not surface as a failure to converge');
    expect(report?.explanation).toContain('iteration cap');
  });

  it('marks the estimate as not existing', () => {
    expect(analyzeComparisons(undefeatedTop).estimateExists).toBe(false);
  });

  it('attaches the report to the thrown error', () => {
    try {
      fit(undefeatedTop);
      expect.unreachable('fit should have refused');
    } catch (error) {
      expect(error).toBeInstanceOf(SeparationError);
      expect((error as SeparationError).report.kind).toBe('complete');
      expect((error as SeparationError).message).toBe((error as SeparationError).report.explanation);
    }
  });
});

describe('quasi complete separation', () => {
  it('refuses even though no single item is undefeated', () => {
    expect(() => fit(dominatingPair)).toThrow(SeparationError);
  });

  it('classifies the failure as quasi complete', () => {
    const report = analyzeComparisons(dominatingPair).separation;
    expect(report?.kind).toBe('quasi-complete');
    expect(report?.undefeated).toEqual([]);
    expect(report?.winless).toEqual([]);
  });

  it('names the dominating group', () => {
    const report = analyzeComparisons(dominatingPair).separation;
    expect(report?.witness?.above).toEqual(['anvil', 'birch']);
    expect(report?.witness?.below).toEqual(['cedar', 'delta']);
  });

  it('counts the crossing comparisons in the explanation', () => {
    const report = analyzeComparisons(dominatingPair).separation;
    expect(report?.explanation).toContain('all 6 comparisons across it');
  });
});

describe('disconnected comparison graph', () => {
  it('refuses to fit', () => {
    expect(() => fit(twoClusters)).toThrow(SeparationError);
  });

  it('classifies the failure as disconnected rather than as separation', () => {
    const report = analyzeComparisons(twoClusters).separation;
    expect(report?.kind).toBe('disconnected');
  });

  it('has no witnessing partition, because nothing crosses the split', () => {
    const report = analyzeComparisons(twoClusters).separation;
    expect(report?.witness).toBeNull();
  });

  it('lists the uncompared groups', () => {
    const report = analyzeComparisons(twoClusters).separation;
    expect(report?.groups).toEqual([
      ['anvil', 'birch'],
      ['cedar', 'delta'],
    ]);
  });

  it('catches an item that appears in no comparison with the rest', () => {
    const data: Comparison[] = [
      times('anvil', 'birch', 'a', 3),
      times('anvil', 'birch', 'b', 3),
      times('cedar', 'delta', 'a', 3),
      times('cedar', 'delta', 'b', 3),
      times('anvil', 'cedar', 'a', 1),
      times('cedar', 'anvil', 'a', 1),
      times('echo', 'foxtrot', 'a', 2),
      times('echo', 'foxtrot', 'b', 2),
    ];
    const report = analyzeComparisons(data).separation;
    expect(report?.kind).toBe('disconnected');
    expect(report?.groups).toHaveLength(2);
  });
});

describe('inputs that are fine', () => {
  it('accepts a three cycle, where every item both wins and loses', () => {
    const cycle: Comparison[] = [
      times('anvil', 'birch', 'a', 1),
      times('birch', 'cedar', 'a', 1),
      times('cedar', 'anvil', 'a', 1),
    ];
    const report = analyzeComparisons(cycle);
    expect(report.estimateExists).toBe(true);
    expect(report.separation).toBeNull();
    const result = fit(cycle);
    for (const entry of result.items) expect(entry.strength).toBeCloseTo(0, 10);
  });

  it('accepts the separated tournament once one crossing loss is added', () => {
    const rescued = [...undefeatedTop, times('birch', 'anvil', 'a', 1)];
    expect(analyzeComparisons(rescued).estimateExists).toBe(true);
    expect(() => fit(rescued)).not.toThrow();
  });

  it('treats a modelled tie as evidence in both directions', () => {
    const rescued = [...undefeatedTop, times('anvil', 'birch', 'tie', 1)];
    expect(analyzeComparisons(rescued, { ties: 'davidson' }).estimateExists).toBe(true);
    expect(() => fit(rescued, { ties: 'davidson' })).not.toThrow();
  });

  it('treats a split tie the same way', () => {
    const rescued = [...undefeatedTop, times('anvil', 'birch', 'tie', 1)];
    expect(analyzeComparisons(rescued, { ties: 'split' }).estimateExists).toBe(true);
  });

  it('does not let a dropped tie rescue anything', () => {
    const rescued = [...undefeatedTop, times('anvil', 'birch', 'tie', 1)];
    const report = analyzeComparisons(rescued, { ties: 'drop' });
    expect(report.estimateExists).toBe(false);
    expect(report.separation?.undefeated).toEqual(['anvil']);
  });

  it('says so when the tie policy is what disconnected the graph', () => {
    const data: Comparison[] = [
      times('anvil', 'birch', 'a', 4),
      times('anvil', 'birch', 'b', 3),
      times('birch', 'cedar', 'tie', 5),
    ];
    expect(analyzeComparisons(data).estimateExists).toBe(true);
    const dropped = analyzeComparisons(data, { ties: 'drop' });
    expect(dropped.estimateExists).toBe(false);
    expect(dropped.separation?.explanation).toContain('ties: "drop" removed 5 tie results');
    expect(dropped.discardedTieCount).toBe(5);
  });
});

describe('partition mode', () => {
  it('places the undefeated item alone at the top with a certain rank', () => {
    const result = fit(undefeatedTop, { onSeparation: 'partition' });
    const anvil = result.items.find((entry) => entry.item === 'anvil')!;
    expect(anvil.rank).toBe(1);
    expect(anvil.rankInterval).toEqual([1, 1]);
  });

  it('gives the undefeated item no strength interval, because nothing measured it', () => {
    const result = fit(undefeatedTop, { onSeparation: 'partition' });
    const anvil = result.items.find((entry) => entry.item === 'anvil')!;
    expect(anvil.stdError).toBeNull();
    expect(anvil.interval).toBeNull();
  });

  it('still ranks the items it can rank', () => {
    const data = [
      ...undefeatedTop,
      times('birch', 'cedar', 'a', 40),
      times('birch', 'cedar', 'b', 4),
    ];
    const result = fit(data, { onSeparation: 'partition' });
    const birch = result.items.find((entry) => entry.item === 'birch')!;
    const cedar = result.items.find((entry) => entry.item === 'cedar')!;
    expect(birch.rankInterval).toEqual([2, 2]);
    expect(cedar.rankInterval).toEqual([3, 3]);
  });

  it('refuses to order two clusters that never met', () => {
    const result = fit(twoClusters, { onSeparation: 'partition' });
    const of = (name: string) => result.items.find((entry) => entry.item === name)!;
    // cedar beat delta nine times out of ten, so that one pair is settled and
    // narrows both of their intervals. Nothing else is: cedar could still be
    // first overall or third, because it never played anvil or birch.
    expect(of('cedar').rankInterval).toEqual([1, 3]);
    expect(of('delta').rankInterval).toEqual([2, 4]);
    // anvil versus birch was five to three, which settles nothing at all.
    expect(of('anvil').rankInterval).toEqual([1, 4]);
    expect(of('birch').rankInterval).toEqual([1, 4]);
    expect(result.incomparableComponents).toEqual([[0, 1]]);
  });

  it('returns null rather than a number for a cross component standard error', () => {
    const result = fit(twoClusters, { onSeparation: 'partition' });
    expect(result.stdErrorOfDifference('anvil', 'cedar')).toBeNull();
    expect(result.stdErrorOfDifference('anvil', 'birch')).toBeGreaterThan(0);
  });

  it('refuses to quote a win probability across components', () => {
    const result = fit(twoClusters, { onSeparation: 'partition' });
    expect(() => winProbability(result, 'anvil', 'cedar')).toThrow(/different components/);
    expect(() => winProbability(result, 'anvil', 'birch')).not.toThrow();
  });

  it('keeps the original graph report, not the restricted one', () => {
    const result = fit(twoClusters, { onSeparation: 'partition' });
    expect(result.graph.estimateExists).toBe(false);
    expect(result.graph.comparisonCount).toBe(18);
  });

  it('orders components that the win graph does order', () => {
    const result = fit(dominatingPair, { onSeparation: 'partition' });
    expect(result.components).toEqual([
      ['anvil', 'birch'],
      ['cedar', 'delta'],
    ]);
    expect(result.incomparableComponents).toEqual([]);
    const cedar = result.items.find((entry) => entry.item === 'cedar')!;
    expect(cedar.rankInterval[0]).toBe(3);
  });
});

describe('scale', () => {
  it('walks a long chain of items without overflowing the call stack', () => {
    const data: Comparison[] = [];
    for (let k = 0; k < 20_000; k++) data.push({ a: `item-${k}`, b: `item-${k + 1}`, outcome: 'a' });
    const report = analyzeComparisons(data);
    expect(report.estimateExists).toBe(false);
    expect(report.weakComponents).toHaveLength(1);
    expect(report.strongComponents).toHaveLength(20_001);
    expect(report.separation?.undefeated).toEqual(['item-0']);
  });

  it('does not print every group when a dataset shatters into many', () => {
    const data: Comparison[] = [];
    for (let k = 0; k < 500; k++) {
      data.push({ a: `left-${k}`, b: `right-${k}`, outcome: 'a' });
      data.push({ a: `left-${k}`, b: `right-${k}`, outcome: 'b' });
    }
    const report = analyzeComparisons(data);
    expect(report.weakComponents).toHaveLength(500);
    expect(report.separation?.explanation).toContain('496 further groups');
  });
});

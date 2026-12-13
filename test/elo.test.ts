import { describe, expect, it } from 'vitest';
import { fit, InvalidComparisonError, NotComparableError, toElo, winProbability } from '../src/index.js';
import type { Comparison } from '../src/index.js';

// Two items, ten wins against one. The Bradley-Terry estimate is the observed
// odds, so the log strength gap is ln(10) and its variance is 1/10 + 1/1.
const tenToOne: Comparison[] = [
  { a: 'anvil', b: 'birch', outcome: 'a', count: 10 },
  { a: 'anvil', b: 'birch', outcome: 'b', count: 1 },
];
const perUnit = 400 / Math.LN10;

describe('the Elo scale', () => {
  it('puts ten to one odds exactly 400 points apart, centred on 1000', () => {
    const [top, bottom] = toElo(fit(tenToOne));
    expect(top!.item).toBe('anvil');
    expect(top!.rating).toBeCloseTo(1200, 6);
    expect(bottom!.rating).toBeCloseTo(800, 6);
    expect(top!.rank).toBe(1);
    expect(bottom!.rankInterval).toEqual(fit(tenToOne).items[1]!.rankInterval);
  });

  it('scales the standard error and interval with the rating', () => {
    const [top] = toElo(fit(tenToOne));
    // Half the gap each under the sum to zero constraint: sqrt(1.1) / 2.
    const expected = (perUnit * Math.sqrt(1.1)) / 2;
    expect(top!.stdError!).toBeCloseTo(expected, 3);
    expect(top!.interval![0]).toBeCloseTo(1200 - 1.959964 * expected, 2);
    expect(top!.interval![1]).toBeCloseTo(1200 + 1.959964 * expected, 2);
  });

  it('honours scale and base', () => {
    const [top, bottom] = toElo(fit(tenToOne), { scale: 100, base: 0 });
    expect(top!.rating).toBeCloseTo(50, 6);
    expect(bottom!.rating).toBeCloseTo(-50, 6);
  });

  it('pins an anchor and measures every error against it', () => {
    const result = fit(tenToOne, { confidenceLevel: 0.9 });
    const [top, bottom] = toElo(result, { anchor: { item: 'birch', rating: 1000 } });
    expect(bottom!.rating).toBe(1000);
    expect(bottom!.stdError).toBe(0);
    expect(bottom!.interval).toEqual([1000, 1000]);
    expect(top!.rating).toBeCloseTo(1400, 6);
    // The whole gap now, not half of it: sqrt(1/10 + 1/1).
    const expected = perUnit * Math.sqrt(1.1);
    expect(top!.stdError!).toBeCloseTo(expected, 3);
    // And at the level the fit was run with, here 90 percent.
    expect(top!.interval![1]).toBeCloseTo(1400 + 1.644854 * expected, 2);
  });

  it('agrees with the win probability of the fit it came from', () => {
    const result = fit([
      { a: 'anvil', b: 'birch', outcome: 'a', count: 7 },
      { a: 'anvil', b: 'birch', outcome: 'b', count: 3 },
      { a: 'birch', b: 'cedar', outcome: 'a', count: 6 },
      { a: 'birch', b: 'cedar', outcome: 'b', count: 4 },
      { a: 'anvil', b: 'cedar', outcome: 'a', count: 8 },
      { a: 'anvil', b: 'cedar', outcome: 'b', count: 2 },
    ]);
    const ratings = new Map(toElo(result).map((r) => [r.item, r.rating!]));
    const gap = ratings.get('anvil')! - ratings.get('cedar')!;
    const fromElo = 1 / (1 + 10 ** (-gap / 400));
    expect(fromElo).toBeCloseTo(winProbability(result, 'anvil', 'cedar').a, 10);
    const mean = [...ratings.values()].reduce((sum, r) => sum + r, 0) / ratings.size;
    expect(mean).toBeCloseTo(1000, 8);
  });

  it('gives no rating to an item the anchor is not connected to', () => {
    const twoClusters: Comparison[] = [
      { a: 'anvil', b: 'birch', outcome: 'a', count: 5 },
      { a: 'anvil', b: 'birch', outcome: 'b', count: 3 },
      { a: 'cedar', b: 'delta', outcome: 'a', count: 9 },
      { a: 'cedar', b: 'delta', outcome: 'b', count: 1 },
    ];
    const result = fit(twoClusters, { onSeparation: 'partition' });
    const anchored = toElo(result, { anchor: { item: 'anvil', rating: 1500 } });
    const byItem = new Map(anchored.map((r) => [r.item, r]));
    expect(byItem.get('anvil')!.rating).toBe(1500);
    expect(byItem.get('birch')!.rating).toBeCloseTo(1500 - perUnit * Math.log(5 / 3), 6);
    expect(byItem.get('cedar')!.rating).toBeNull();
    expect(byItem.get('delta')!.interval).toBeNull();
    // Without an anchor each component is centred on the base by itself.
    for (const rating of toElo(result)) expect(rating.rating).not.toBeNull();
  });

  it('refuses an unknown anchor and nonsense units', () => {
    const result = fit(tenToOne);
    expect(() => toElo(result, { anchor: { item: 'Anvil', rating: 1000 } })).toThrow(NotComparableError);
    expect(() => toElo(result, { scale: 0 })).toThrow(InvalidComparisonError);
    expect(() => toElo(result, { base: Number.NaN })).toThrow(InvalidComparisonError);
    expect(() => toElo(result, { anchor: { item: 'anvil', rating: Infinity } })).toThrow(InvalidComparisonError);
  });
});

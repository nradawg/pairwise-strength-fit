import { describe, expect, it } from 'vitest';
import {
  analyzeComparisons,
  fit,
  InvalidComparisonError,
  NotComparableError,
  PairwiseFitError,
  SeparationError,
  winProbability,
} from '../src/index.js';
import type { Comparison } from '../src/index.js';

const sound: Comparison[] = [
  { a: 'anvil', b: 'birch', outcome: 'a', count: 7 },
  { a: 'anvil', b: 'birch', outcome: 'b', count: 3 },
  { a: 'birch', b: 'cedar', outcome: 'a', count: 6 },
  { a: 'birch', b: 'cedar', outcome: 'b', count: 4 },
  { a: 'anvil', b: 'cedar', outcome: 'a', count: 8 },
  { a: 'anvil', b: 'cedar', outcome: 'b', count: 2 },
];

describe('the comparison list', () => {
  it('refuses a non array', () => {
    expect(() => fit(undefined as unknown as Comparison[])).toThrow(InvalidComparisonError);
  });

  it('refuses an empty list rather than returning equal strengths', () => {
    try {
      fit([]);
      expect.unreachable('fit should have refused');
    } catch (error) {
      expect(error).toBeInstanceOf(InvalidComparisonError);
      expect((error as Error).message).toContain('both read as a result when they are not');
    }
  });

  it('refuses a null entry', () => {
    const data = [...sound, null as unknown as Comparison];
    expect(() => fit(data)).toThrow(/is not an object/);
  });

  it('refuses a missing item name', () => {
    const data = [...sound, { b: 'cedar', outcome: 'a' } as unknown as Comparison];
    expect(() => fit(data)).toThrow(/item name "a"/);
  });

  it('refuses an empty item name', () => {
    const data = [...sound, { a: '', b: 'cedar', outcome: 'a' } as Comparison];
    expect(() => fit(data)).toThrow(/non-empty string/);
  });

  it('refuses a non string item name', () => {
    const data = [...sound, { a: 'anvil', b: 42, outcome: 'a' } as unknown as Comparison];
    expect(() => fit(data)).toThrow(/item name "b"/);
  });

  it('refuses a self comparison', () => {
    const data = [...sound, { a: 'anvil', b: 'anvil', outcome: 'a' } as Comparison];
    expect(() => fit(data)).toThrow(/compares "anvil" against itself/);
  });

  it('refuses an unknown outcome', () => {
    const data = [...sound, { a: 'anvil', b: 'cedar', outcome: 'draw' } as unknown as Comparison];
    expect(() => fit(data)).toThrow(/not one of "a", "b" or "tie"/);
  });

  it('refuses a fractional count', () => {
    const data = [...sound, { a: 'anvil', b: 'cedar', outcome: 'a', count: 1.5 } as Comparison];
    expect(() => fit(data)).toThrow(/not a positive integer/);
  });

  it('refuses a zero count', () => {
    const data = [...sound, { a: 'anvil', b: 'cedar', outcome: 'a', count: 0 } as Comparison];
    expect(() => fit(data)).toThrow(/not a positive integer/);
  });

  it('refuses a negative count', () => {
    const data = [...sound, { a: 'anvil', b: 'cedar', outcome: 'a', count: -2 } as Comparison];
    expect(() => fit(data)).toThrow(/not a positive integer/);
  });

  it('refuses a non numeric count', () => {
    const data = [...sound, { a: 'anvil', b: 'cedar', outcome: 'a', count: '3' } as unknown as Comparison];
    expect(() => fit(data)).toThrow(/not a positive integer/);
  });

  it('reports the position of the offending entry', () => {
    const data = [...sound, { a: 'anvil', b: 'anvil', outcome: 'a' } as Comparison];
    try {
      fit(data);
      expect.unreachable('fit should have refused');
    } catch (error) {
      expect((error as InvalidComparisonError).index).toBe(sound.length);
    }
  });

  it('leaves a null index for whole input problems', () => {
    try {
      fit([]);
      expect.unreachable('fit should have refused');
    } catch (error) {
      expect((error as InvalidComparisonError).index).toBeNull();
    }
  });

  it('accepts a comparison with no explicit count', () => {
    expect(() => fit([...sound, { a: 'anvil', b: 'cedar', outcome: 'b' }])).not.toThrow();
  });
});

describe('the options object', () => {
  it('refuses an unknown tie policy', () => {
    expect(() => fit(sound, { ties: 'half' as never })).toThrow(/not one of "davidson", "split" or "drop"/);
  });

  it('refuses an unknown separation policy', () => {
    expect(() => fit(sound, { onSeparation: 'ignore' as never })).toThrow(/not one of "error" or "partition"/);
  });

  it('refuses an unknown rank adjustment', () => {
    expect(() => fit(sound, { rankAdjustment: 'holm' as never })).toThrow(/not one of "none" or "bonferroni"/);
  });

  it('refuses a zero iteration budget', () => {
    expect(() => fit(sound, { maxIterations: 0 })).toThrow(/not a positive integer/);
  });

  it('refuses a fractional iteration budget', () => {
    expect(() => fit(sound, { maxIterations: 10.5 })).toThrow(/not a positive integer/);
  });

  it('refuses a non positive tolerance', () => {
    expect(() => fit(sound, { tolerance: 0 })).toThrow(/not a finite positive number/);
  });

  it('refuses an infinite tolerance', () => {
    expect(() => fit(sound, { tolerance: Number.POSITIVE_INFINITY })).toThrow(/not a finite positive number/);
  });

  it('refuses a confidence level given as a percentage', () => {
    expect(() => fit(sound, { confidenceLevel: 95 })).toThrow(/not strictly between zero and one/);
  });

  it('refuses a confidence level of one', () => {
    expect(() => fit(sound, { confidenceLevel: 1 })).toThrow(/not strictly between zero and one/);
  });

  it('validates options before touching the data', () => {
    expect(() => fit([], { ties: 'half' as never })).toThrow(/not one of "davidson", "split" or "drop"/);
  });

  it('applies the same validation to the analysis entry point', () => {
    expect(() => analyzeComparisons(sound, { ties: 'half' as never })).toThrow(InvalidComparisonError);
  });
});

describe('pairwise queries', () => {
  it('refuses an unknown item in a win probability', () => {
    expect(() => winProbability(fit(sound), 'anvil', 'dogwood')).toThrow(NotComparableError);
  });

  it('names the item it could not find', () => {
    try {
      winProbability(fit(sound), 'dogwood', 'anvil');
      expect.unreachable('the query should have refused');
    } catch (error) {
      expect((error as Error).message).toContain('"dogwood"');
    }
  });
});

describe('error classes', () => {
  it('share one base class', () => {
    const cases: (() => unknown)[] = [
      () => fit([]),
      () => fit([{ a: 'anvil', b: 'birch', outcome: 'a' }]),
      () => fit(sound).stdErrorOfDifference('anvil', 'dogwood'),
    ];
    for (const attempt of cases) {
      expect(attempt).toThrow(PairwiseFitError);
    }
  });

  it('carry their own class name', () => {
    try {
      fit([{ a: 'anvil', b: 'birch', outcome: 'a' }]);
      expect.unreachable('fit should have refused');
    } catch (error) {
      expect((error as Error).name).toBe('SeparationError');
      expect(error).toBeInstanceOf(SeparationError);
      expect(error).toBeInstanceOf(PairwiseFitError);
      expect(error).toBeInstanceOf(Error);
    }
  });
});

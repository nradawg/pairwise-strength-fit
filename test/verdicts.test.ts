import { describe, expect, it } from 'vitest';
import { comparisonsFromVerdicts, fit, InvalidComparisonError, parseVerdicts, toElo } from '../src/index.js';

describe('reading judge verdicts', () => {
  it('reads a winner given as an item name, in either slot', () => {
    const { comparisons, skipped } = comparisonsFromVerdicts([
      { a: 'anvil', b: 'birch', winner: 'anvil' },
      { a: 'anvil', b: 'birch', winner: 'birch' },
    ]);
    expect(comparisons).toEqual([
      { a: 'anvil', b: 'birch', outcome: 'a' },
      { a: 'anvil', b: 'birch', outcome: 'b' },
    ]);
    expect(skipped).toEqual([]);
  });

  it('reads positional and tie labels without caring about case or padding', () => {
    const { comparisons } = comparisonsFromVerdicts([
      { a: 'anvil', b: 'birch', winner: 'A' },
      { a: 'anvil', b: 'birch', winner: ' b ' },
      { a: 'anvil', b: 'birch', winner: 'Tie' },
      { a: 'anvil', b: 'birch', winner: null },
      { a: 'anvil', b: 'birch', winner: 2 },
    ]);
    expect(comparisons.map((c) => c.outcome)).toEqual(['a', 'b', 'tie', 'tie', 'b']);
  });

  it('reads arena style records through the field options', () => {
    const { comparisons } = comparisonsFromVerdicts(
      [
        { model_a: 'anvil', model_b: 'birch', winner: 'model_b' },
        { model_a: 'anvil', model_b: 'birch', winner: 'tie (bothbad)' },
      ],
      { aField: 'model_a', bField: 'model_b' },
    );
    expect(comparisons.map((c) => c.outcome)).toEqual(['b', 'tie']);
  });

  it('carries a count through', () => {
    const { comparisons } = comparisonsFromVerdicts([{ a: 'anvil', b: 'birch', winner: 'a', count: 4 }]);
    expect(comparisons).toEqual([{ a: 'anvil', b: 'birch', outcome: 'a', count: 4 }]);
  });

  it('refuses an unreadable winner by default and names the record', () => {
    try {
      comparisonsFromVerdicts([
        { a: 'anvil', b: 'birch', winner: 'anvil' },
        { a: 'anvil', b: 'birch', winner: 'I think the first answer is better' },
      ]);
      expect.unreachable('should have refused');
    } catch (error) {
      expect(error).toBeInstanceOf(InvalidComparisonError);
      expect((error as InvalidComparisonError).index).toBe(1);
      expect((error as Error).message).toContain('onInvalid');
    }
  });

  it('sets unreadable records aside under skip and reports every one', () => {
    const { comparisons, skipped } = comparisonsFromVerdicts(
      [
        { a: 'anvil', b: 'birch', winner: 'anvil' },
        { a: 'anvil', b: 'birch', winner: 'unsure' },
        { a: 'anvil', winner: 'anvil' },
        'not a record',
        { a: 'anvil', b: 'anvil', winner: 'a' },
        { a: 'anvil', b: 'birch' },
      ],
      { onInvalid: 'skip' },
    );
    expect(comparisons).toHaveLength(1);
    expect(skipped.map((s) => s.index)).toEqual([1, 2, 3, 4, 5]);
  });

  it('refuses a winner that is both an item name and a label for the other reading, even under skip', () => {
    // The item in slot a is literally named "b".
    expect(() => comparisonsFromVerdicts([{ a: 'b', b: 'birch', winner: 'b' }], { onInvalid: 'skip' })).toThrow(
      /both the name of the item in slot a and a label/,
    );
    expect(() => comparisonsFromVerdicts([{ a: 'tie', b: 'birch', winner: 'tie' }])).toThrow(InvalidComparisonError);
  });

  it('accepts a name that agrees with its label, and a collision removed by custom labels', () => {
    expect(comparisonsFromVerdicts([{ a: 'a', b: 'b', winner: 'b' }]).comparisons[0]!.outcome).toBe('b');
    const custom = comparisonsFromVerdicts([{ a: 'tie', b: 'birch', winner: 'tie' }], { tieLabels: ['draw'] });
    expect(custom.comparisons[0]!.outcome).toBe('a');
  });

  it('can treat a null winner as a judge that did not answer', () => {
    const { comparisons, skipped } = comparisonsFromVerdicts([{ a: 'anvil', b: 'birch', winner: null }], {
      nullIsTie: false,
      onInvalid: 'skip',
    });
    expect(comparisons).toEqual([]);
    expect(skipped).toHaveLength(1);
  });

  it('refuses overlapping label lists and unknown policies', () => {
    expect(() => comparisonsFromVerdicts([], { tieLabels: ['a'] })).toThrow(InvalidComparisonError);
    expect(() => comparisonsFromVerdicts([], { onInvalid: 'ignore' as 'skip' })).toThrow(InvalidComparisonError);
    expect(() => comparisonsFromVerdicts('x' as unknown as unknown[])).toThrow(InvalidComparisonError);
  });
});

describe('parsing verdict text', () => {
  const jsonl = [
    '{"a":"anvil","b":"birch","winner":"anvil"}',
    '',
    '{"a":"anvil","b":"birch","winner":"tie"}',
    '{"a":"anvil","b":"birch","winner":',
    '{"a":"anvil","b":"birch","winner":"birch"}',
  ].join('\n');

  it('reports one based line numbers for JSONL', () => {
    try {
      parseVerdicts(jsonl);
      expect.unreachable('should have refused');
    } catch (error) {
      expect((error as InvalidComparisonError).index).toBe(4);
    }
    const { comparisons, skipped } = parseVerdicts(jsonl, { onInvalid: 'skip' });
    expect(comparisons.map((c) => c.outcome)).toEqual(['a', 'tie', 'b']);
    expect(skipped).toEqual([{ index: 4, reason: 'Line 4 is not valid JSON.' }]);
  });

  it('accepts windows line endings and a single JSON array', () => {
    expect(parseVerdicts(jsonl.replace(/\n/g, '\r\n'), { onInvalid: 'skip' }).comparisons).toHaveLength(3);
    const array = parseVerdicts('[{"a":"anvil","b":"birch","winner":"a"},{"a":"anvil","b":"birch","winner":"b"}]');
    expect(array.comparisons.map((c) => c.outcome)).toEqual(['a', 'b']);
    expect(() => parseVerdicts('[{"a":')).toThrow(InvalidComparisonError);
    expect(() => parseVerdicts(42 as unknown as string)).toThrow(InvalidComparisonError);
  });

  it('feeds a fit end to end', () => {
    const lines: string[] = [];
    for (let k = 0; k < 10; k++) lines.push('{"a":"anvil","b":"birch","winner":"anvil"}');
    lines.push('{"a":"birch","b":"anvil","winner":"a"}');
    const ratings = toElo(fit(parseVerdicts(lines.join('\n')).comparisons));
    expect(ratings.map((r) => r.item)).toEqual(['anvil', 'birch']);
    expect(ratings[0]!.rating! - ratings[1]!.rating!).toBeCloseTo(400, 6);
  });
});

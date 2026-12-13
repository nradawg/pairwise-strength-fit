import { describe, expect, it } from 'vitest';
import { runCli } from '../src/cli.js';

const lines: string[] = [];
for (let k = 0; k < 10; k++) lines.push('{"a":"anvil","b":"birch","winner":"anvil"}');
lines.push('{"a":"anvil","b":"birch","winner":"birch"}');
const tenToOne = lines.join('\n');
const reader = (text: string) => () => text;

describe('the command line', () => {
  it('writes a leaderboard with Elo ratings and exits zero', () => {
    const result = runCli([], reader(tenToOne));
    expect(result.exitCode).toBe(0);
    const body = JSON.parse(result.stdout);
    expect(body.ok).toBe(true);
    expect(body.items.map((i: { item: string }) => i.item)).toEqual(['anvil', 'birch']);
    expect(body.items[0].rating).toBeCloseTo(1200, 4);
    expect(body.items[1].rating).toBeCloseTo(800, 4);
    expect(body.items[0].wins).toBe(10);
    expect(body.comparisonCount).toBe(11);
    expect(body.skipped).toEqual([]);
  });

  it('passes the file argument to the reader, and null for standard input', () => {
    const seen: (string | null)[] = [];
    const read = (path: string | null) => {
      seen.push(path);
      return tenToOne;
    };
    runCli(['verdicts.jsonl'], read);
    runCli(['-'], read);
    runCli([], read);
    expect(seen).toEqual(['verdicts.jsonl', null, null]);
  });

  it('exits two with a machine readable reason when the data hold no ranking', () => {
    const result = runCli([], reader('{"a":"anvil","b":"birch","winner":"anvil"}'));
    expect(result.exitCode).toBe(2);
    const body = JSON.parse(result.stdout);
    expect(body.ok).toBe(false);
    expect(body.error.name).toBe('SeparationError');
    expect(body.error.separation.kind).toBe('complete');
    expect(body.error.separation.undefeated).toEqual(['anvil']);
    expect(result.stderr).toContain('SeparationError');
  });

  it('exits two on an unreadable verdict unless told to skip it', () => {
    const text = `${tenToOne}\n{"a":"anvil","b":"birch","winner":"hard to say"}`;
    expect(runCli([], reader(text)).exitCode).toBe(2);
    const skipping = runCli(['--skip-invalid'], reader(text));
    expect(skipping.exitCode).toBe(0);
    expect(JSON.parse(skipping.stdout).skipped).toHaveLength(1);
  });

  it('honours the field, anchor and partition options', () => {
    const arena = '{"model_a":"anvil","model_b":"birch","winner":"model_a"}';
    const result = runCli(
      ['--a-field', 'model_a', '--b-field', 'model_b', '--partition', '--anchor', 'birch=900'],
      reader(arena),
    );
    expect(result.exitCode).toBe(0);
    const body = JSON.parse(result.stdout);
    expect(body.components).toEqual([['anvil'], ['birch']]);
    expect(body.items.find((i: { item: string }) => i.item === 'birch').rating).toBe(900);
    expect(body.items.find((i: { item: string }) => i.item === 'anvil').rating).toBeNull();
  });

  it('exits one on a usage or read problem', () => {
    expect(runCli(['--nope'], reader('')).exitCode).toBe(1);
    expect(runCli(['--ties'], reader('')).exitCode).toBe(1);
    expect(runCli(['--anchor', 'birch'], reader('')).exitCode).toBe(1);
    expect(runCli(['one', 'two'], reader('')).exitCode).toBe(1);
    const unreadable = runCli(['missing.jsonl'], () => {
      throw new Error('no such file');
    });
    expect(unreadable.exitCode).toBe(1);
    expect(unreadable.stderr).toContain('missing.jsonl');
    expect(runCli(['--help'], reader('')).stdout).toContain('Usage:');
  });
});

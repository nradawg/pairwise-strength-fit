import { InvalidComparisonError } from './errors.js';
import type { Comparison } from './types.js';

/** What to do with a record that cannot be read as a verdict. */
export type InvalidVerdictPolicy = 'error' | 'skip';

export interface VerdictOptions {
  /** Field holding the first item's name. Default `a`. */
  readonly aField?: string;
  /** Field holding the second item's name. Default `b`. */
  readonly bField?: string;
  /** Field holding the verdict. Default `winner`. */
  readonly winnerField?: string;
  /**
   * Values of the winner field that mean the first slot won, compared after
   * trimming and lower casing. Default `a`, `model_a`, `left`, `1`.
   */
  readonly aLabels?: readonly string[];
  /** As `aLabels`, for the second slot. Default `b`, `model_b`, `right`, `2`. */
  readonly bLabels?: readonly string[];
  /**
   * Values of the winner field that mean nobody won. Default `tie`, `draw`,
   * `both`, `neither`, `tie (bothbad)`. A JSON null always counts as a tie
   * unless `nullIsTie` is false.
   */
  readonly tieLabels?: readonly string[];
  /** Default true. Set false when a null winner means the judge failed to answer. */
  readonly nullIsTie?: boolean;
  /**
   * Default `error`. A judge that returns free text will produce verdicts that
   * cannot be read, and `skip` sets those aside and reports every one of them
   * in `skipped` instead of stopping at the first.
   */
  readonly onInvalid?: InvalidVerdictPolicy;
}

export interface SkippedVerdict {
  /** Position in the record array, or the one based line number for JSONL text. */
  readonly index: number;
  readonly reason: string;
}

export interface VerdictReport {
  readonly comparisons: Comparison[];
  /** Records set aside under `onInvalid: 'skip'`. Always empty under `error`. */
  readonly skipped: SkippedVerdict[];
}

const DEFAULT_A_LABELS = ['a', 'model_a', 'left', '1'];
const DEFAULT_B_LABELS = ['b', 'model_b', 'right', '2'];
const DEFAULT_TIE_LABELS = ['tie', 'draw', 'both', 'neither', 'tie (bothbad)'];

type Slot = 'a' | 'b' | 'tie';

interface Resolved {
  readonly aField: string;
  readonly bField: string;
  readonly winnerField: string;
  readonly labels: ReadonlyMap<string, Slot>;
  readonly nullIsTie: boolean;
  readonly onInvalid: InvalidVerdictPolicy;
}

function resolve(options: VerdictOptions): Resolved {
  const onInvalid = options.onInvalid ?? 'error';
  if (onInvalid !== 'error' && onInvalid !== 'skip') {
    throw new InvalidComparisonError(
      `The onInvalid option is ${JSON.stringify(onInvalid)}, which is not one of "error" or "skip". The choice decides whether unreadable verdicts stop the run or are set aside, so it is not guessed at.`,
    );
  }
  const labels = new Map<string, Slot>();
  const groups: [Slot, readonly string[]][] = [
    ['a', options.aLabels ?? DEFAULT_A_LABELS],
    ['b', options.bLabels ?? DEFAULT_B_LABELS],
    ['tie', options.tieLabels ?? DEFAULT_TIE_LABELS],
  ];
  for (const [slot, values] of groups) {
    for (const value of values) {
      const key = String(value).trim().toLowerCase();
      const existing = labels.get(key);
      if (existing !== undefined && existing !== slot) {
        throw new InvalidComparisonError(
          `The label ${JSON.stringify(key)} is listed for both "${existing}" and "${slot}". A verdict carrying it would have two readings, so the label lists must not overlap.`,
        );
      }
      labels.set(key, slot);
    }
  }
  return {
    aField: options.aField ?? 'a',
    bField: options.bField ?? 'b',
    winnerField: options.winnerField ?? 'winner',
    labels,
    nullIsTie: options.nullIsTie ?? true,
    onInvalid,
  };
}

/** Returns the comparison, or a string saying why the record cannot be read. */
function readVerdict(record: unknown, where: string, resolved: Resolved): Comparison | string {
  if (typeof record !== 'object' || record === null || Array.isArray(record)) {
    return `${where} is not an object, so it has no fields to read a verdict from.`;
  }
  const fields = record as Record<string, unknown>;
  const a = fields[resolved.aField];
  const b = fields[resolved.bField];
  if (typeof a !== 'string' || a.length === 0) {
    return `${where} has no non-empty string in the field "${resolved.aField}", which is where the first item's name is read from. Pass aField if your records use another name for it.`;
  }
  if (typeof b !== 'string' || b.length === 0) {
    return `${where} has no non-empty string in the field "${resolved.bField}", which is where the second item's name is read from. Pass bField if your records use another name for it.`;
  }
  if (a === b) {
    return `${where} compares "${a}" against itself, which carries no information about relative strength.`;
  }
  const count = fields['count'];
  if (count !== undefined && (typeof count !== 'number' || !Number.isInteger(count) || count < 1)) {
    return `${where} has count ${JSON.stringify(count)}, which is not a positive integer.`;
  }
  const extra = count === undefined ? {} : { count: count as number };

  const winner = fields[resolved.winnerField];
  if (winner === null) {
    if (resolved.nullIsTie) return { a, b, outcome: 'tie', ...extra };
    return `${where} has a null "${resolved.winnerField}" and nullIsTie is false, so the judge is taken not to have answered.`;
  }
  if (typeof winner !== 'string' && typeof winner !== 'number') {
    return `${where} has ${winner === undefined ? 'no' : 'a non-string'} "${resolved.winnerField}" field, so no verdict can be read from it. Pass winnerField if your records use another name for it.`;
  }
  const raw = String(winner);
  const byName: Slot | null = raw === a ? 'a' : raw === b ? 'b' : null;
  const byLabel = resolved.labels.get(raw.trim().toLowerCase()) ?? null;
  // A winner field has to encode "nobody" and "the first one" somehow, and every
  // such encoding is also a legal item name. When the two readings disagree the
  // record is refused under either policy: skipping it would be a guess about
  // which reading the caller did not mean.
  if (byName !== null && byLabel !== null && byName !== byLabel) {
    throw new InvalidComparisonError(
      `${where} has "${resolved.winnerField}" equal to ${JSON.stringify(raw)}, which is both the name of the item in slot ${byName} and a label meaning ${byLabel === 'tie' ? 'a tie' : `slot ${byLabel} won`}. The two readings give different results and nothing in the record says which was meant. Rename the item, or pass aLabels, bLabels and tieLabels that do not collide with your item names.`,
    );
  }
  const outcome = byName ?? byLabel;
  if (outcome === null) {
    return `${where} has "${resolved.winnerField}" equal to ${JSON.stringify(raw)}, which is neither of the two item names ("${a}", "${b}") nor a known label for the first slot, the second slot or a tie. Guessing would decide a result the judge never recorded.`;
  }
  return { a, b, outcome, ...extra };
}

function collect(
  records: readonly unknown[],
  where: (k: number) => { index: number; text: string },
  resolved: Resolved,
): VerdictReport {
  const comparisons: Comparison[] = [];
  const skipped: SkippedVerdict[] = [];
  for (let k = 0; k < records.length; k++) {
    const at = where(k);
    const read = readVerdict(records[k], at.text, resolved);
    if (typeof read !== 'string') {
      comparisons.push(read);
    } else if (resolved.onInvalid === 'skip') {
      skipped.push({ index: at.index, reason: read });
    } else {
      throw new InvalidComparisonError(
        `${read} Fix the record, or pass onInvalid: "skip" to set unreadable verdicts aside and have them listed in the result.`,
        at.index,
      );
    }
  }
  return { comparisons, skipped };
}

/**
 * Turn judge verdicts of the shape `{ a, b, winner }` into comparisons.
 *
 * The winner may be either item's name, a positional label such as `a` or
 * `model_b`, or a tie label such as `tie`. A value that reads as a name and as
 * a label with different meanings is refused rather than resolved by a
 * precedence rule, because a silent precedence rule flips results.
 */
export function comparisonsFromVerdicts(records: readonly unknown[], options: VerdictOptions = {}): VerdictReport {
  const resolved = resolve(options);
  if (!Array.isArray(records)) {
    throw new InvalidComparisonError(
      'The records argument must be an array of verdict objects, but it was not an array. Pass parsed records such as [{ a: "alpha", b: "beta", winner: "alpha" }], or hand the raw text to parseVerdicts.',
    );
  }
  return collect(records, (k) => ({ index: k, text: `Verdict at index ${k}` }), resolved);
}

/**
 * Parse JSONL text, one verdict per line, or a single JSON array of verdicts.
 *
 * Blank lines are ignored. A line that is not valid JSON is an invalid verdict
 * like any other and follows `onInvalid`. Indexes in errors and in `skipped`
 * are one based line numbers for JSONL, so they can be pasted into an editor.
 */
export function parseVerdicts(text: string, options: VerdictOptions = {}): VerdictReport {
  const resolved = resolve(options);
  if (typeof text !== 'string') {
    throw new InvalidComparisonError(
      'The text argument must be a string of JSONL or a JSON array, but it was not a string. Read the file as text first, or pass already parsed records to comparisonsFromVerdicts.',
    );
  }
  if (text.trimStart().startsWith('[')) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(text);
    } catch (cause) {
      throw new InvalidComparisonError(
        `The text starts with "[" but is not a valid JSON array: ${(cause as Error).message}. Pass either one JSON array or one JSON object per line.`,
      );
    }
    if (!Array.isArray(parsed)) {
      throw new InvalidComparisonError('The text parsed as JSON but not as an array of verdicts. Pass either one JSON array or one JSON object per line.');
    }
    return collect(parsed, (k) => ({ index: k, text: `Verdict at index ${k}` }), resolved);
  }
  const comparisons: Comparison[] = [];
  const skipped: SkippedVerdict[] = [];
  const lines = text.split(/\r?\n/);
  for (let k = 0; k < lines.length; k++) {
    const content = lines[k]!.trim();
    if (content.length === 0) continue;
    const line = k + 1;
    let record: unknown;
    try {
      record = JSON.parse(content);
    } catch {
      if (resolved.onInvalid === 'skip') {
        skipped.push({ index: line, reason: `Line ${line} is not valid JSON.` });
        continue;
      }
      throw new InvalidComparisonError(
        `Line ${line} is not valid JSON. Each non-blank line must be one JSON object. Fix the line, or pass onInvalid: "skip" to set unreadable verdicts aside and have them listed in the result.`,
        line,
      );
    }
    const part = collect([record], () => ({ index: line, text: `Verdict on line ${line}` }), resolved);
    comparisons.push(...part.comparisons);
    skipped.push(...part.skipped);
  }
  return { comparisons, skipped };
}

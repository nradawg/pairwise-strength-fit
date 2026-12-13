import { toElo } from './elo.js';
import { PairwiseFitError, SeparationError } from './errors.js';
import { fit } from './index.js';
import type { FitOptions, TiePolicy } from './types.js';
import { parseVerdicts } from './verdicts.js';
import type { VerdictOptions } from './verdicts.js';

export interface CliResult {
  /** 0 for a leaderboard, 1 for a usage or read problem, 2 when the data were refused. */
  readonly exitCode: 0 | 1 | 2;
  readonly stdout: string;
  readonly stderr: string;
}

export const USAGE = `Usage: pairwise-strength-fit [file] [options]

Reads judge verdicts as JSONL (one {"a", "b", "winner"} object per line) or as
one JSON array, from the file or from standard input, and writes a leaderboard
as JSON on standard output.

Options:
  --ties <davidson|split|drop>   How ties enter the likelihood. Default davidson.
  --partition                    Fit each component instead of refusing a separated dataset.
  --skip-invalid                 Set unreadable verdicts aside and list them under "skipped".
  --a-field <name>               Field holding the first item. Default a.
  --b-field <name>               Field holding the second item. Default b.
  --winner-field <name>          Field holding the verdict. Default winner.
  --confidence <level>           Coverage of the intervals. Default 0.95.
  --bonferroni                   Family wise rank intervals.
  --anchor <item>=<rating>       Pin one item's Elo rating instead of centring on 1000.
  --help                         Print this text.

Exit status: 0 with a leaderboard, 1 for a usage or read problem, 2 when the
data were refused, in which case standard output still carries a JSON object
saying why.
`;

class UsageError extends Error {}

function round(value: number | null): number | null {
  return value === null ? null : Math.round(value * 1e6) / 1e6;
}

function pair(value: readonly [number, number] | null): [number | null, number | null] | null {
  return value === null ? null : [round(value[0]), round(value[1])];
}

/**
 * The command line entry point as a pure function, so that it can be tested
 * without a process. `read` is handed the file argument, or null for standard
 * input, and returns the text.
 */
export function runCli(argv: readonly string[], read: (path: string | null) => string): CliResult {
  let file: string | null = null;
  const fitOptions: { -readonly [K in keyof FitOptions]: FitOptions[K] } = {};
  const verdictOptions: { -readonly [K in keyof VerdictOptions]: VerdictOptions[K] } = {};
  let anchor: { item: string; rating: number } | undefined;

  try {
    for (let k = 0; k < argv.length; k++) {
      const arg = argv[k]!;
      const value = (): string => {
        const next = argv[++k];
        if (next === undefined) throw new UsageError(`${arg} needs a value.`);
        return next;
      };
      if (arg === '--help' || arg === '-h') return { exitCode: 0, stdout: USAGE, stderr: '' };
      else if (arg === '--ties') fitOptions.ties = value() as TiePolicy;
      else if (arg === '--partition') fitOptions.onSeparation = 'partition';
      else if (arg === '--skip-invalid') verdictOptions.onInvalid = 'skip';
      else if (arg === '--a-field') verdictOptions.aField = value();
      else if (arg === '--b-field') verdictOptions.bField = value();
      else if (arg === '--winner-field') verdictOptions.winnerField = value();
      else if (arg === '--confidence') fitOptions.confidenceLevel = Number(value());
      else if (arg === '--bonferroni') fitOptions.rankAdjustment = 'bonferroni';
      else if (arg === '--anchor') {
        const text = value();
        const cut = text.lastIndexOf('=');
        const rating = cut < 1 ? Number.NaN : Number(text.slice(cut + 1));
        if (!Number.isFinite(rating) || text.slice(cut + 1).trim() === '') {
          throw new UsageError(`--anchor expects <item>=<rating>, for example --anchor baseline=1000, but got ${JSON.stringify(text)}.`);
        }
        anchor = { item: text.slice(0, cut), rating };
      } else if (arg.startsWith('-') && arg !== '-') throw new UsageError(`Unknown option ${arg}.`);
      else if (file !== null) throw new UsageError(`More than one input file was given: ${file} and ${arg}.`);
      else file = arg;
    }
  } catch (error) {
    if (error instanceof UsageError) return { exitCode: 1, stdout: '', stderr: `${error.message}\n\n${USAGE}` };
    throw error;
  }

  let text: string;
  try {
    text = read(file === '-' ? null : file);
  } catch (error) {
    return { exitCode: 1, stdout: '', stderr: `Could not read ${file ?? 'standard input'}: ${(error as Error).message}\n` };
  }

  try {
    const verdicts = parseVerdicts(text, verdictOptions);
    const result = fit(verdicts.comparisons, fitOptions);
    const ratings = new Map(toElo(result, anchor === undefined ? {} : { anchor }).map((r) => [r.item, r]));
    const body = {
      ok: true,
      items: result.items.map((entry) => ({
        rank: entry.rank,
        rankInterval: entry.rankInterval,
        item: entry.item,
        rating: round(ratings.get(entry.item)!.rating),
        ratingInterval: pair(ratings.get(entry.item)!.interval),
        strength: round(entry.strength),
        stdError: round(entry.stdError),
        interval: pair(entry.interval),
        wins: entry.wins,
        losses: entry.losses,
        ties: entry.ties,
        component: entry.component,
      })),
      components: result.components,
      incomparableComponents: result.incomparableComponents,
      tieParameter: round(result.tieParameter),
      comparisonCount: result.graph.comparisonCount,
      skipped: verdicts.skipped,
    };
    return { exitCode: 0, stdout: `${JSON.stringify(body, null, 2)}\n`, stderr: '' };
  } catch (error) {
    if (!(error instanceof PairwiseFitError)) throw error;
    const body = {
      ok: false,
      error: {
        name: error.name,
        message: error.message,
        separation: error instanceof SeparationError ? error.report : null,
      },
    };
    return { exitCode: 2, stdout: `${JSON.stringify(body, null, 2)}\n`, stderr: `${error.name}: ${error.message}\n` };
  }
}

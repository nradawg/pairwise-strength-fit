import { InvalidComparisonError, NotComparableError } from './errors.js';
import type { FitResult } from './types.js';

export interface EloOptions {
  /** Rating points per factor of ten in the odds. Default 400. */
  readonly scale?: number;
  /** Rating given to the average item of each component. Default 1000. Ignored when `anchor` is set. */
  readonly base?: number;
  /**
   * Pin one item to a fixed rating and report every other item relative to
   * it, the way public leaderboards pin a reference model. Items outside the
   * anchor's component get a null rating, since nothing connects them to it.
   */
  readonly anchor?: { readonly item: string; readonly rating: number };
}

export interface EloRating {
  readonly item: string;
  /** Null only for an item outside the anchor's component. */
  readonly rating: number | null;
  /**
   * Standard error of `rating`. Without an anchor this is the error of the
   * centred strength; with one it is the error of the difference to the
   * anchor, so the anchor itself has an error of exactly zero.
   */
  readonly stdError: number | null;
  /** At the confidence level the fit was run with. */
  readonly interval: readonly [number, number] | null;
  readonly component: number;
  readonly rank: number;
  readonly rankInterval: readonly [number, number];
}

function finite(value: unknown, name: string, positive: boolean): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || (positive && value <= 0)) {
    throw new InvalidComparisonError(
      `The ${name} option is ${JSON.stringify(value)}, which is not a finite${positive ? ' positive' : ''} number. It sets the units every rating is reported in, so it is not guessed at.`,
    );
  }
  return value;
}

/**
 * Re-express a fit on the Elo scale: `base + scale * log10(strength ratio)`.
 *
 * This is a change of units and nothing else. A gap of `scale` points means
 * ten to one odds among decisive results, exactly as a gap of ln(10) in
 * `strength` does, and the refusals carry over: ratings in different
 * components share no origin, so their difference means nothing.
 */
export function toElo(result: FitResult, options: EloOptions = {}): EloRating[] {
  const scale = finite(options.scale ?? 400, 'scale', true);
  const base = finite(options.base ?? 1000, 'base', false);
  const perUnit = scale / Math.LN10;

  // The fit does not carry its confidence level, but every interval it built
  // is strength plus or minus the same multiple of the standard error.
  let z: number | null = null;
  for (const entry of result.items) {
    if (entry.interval !== null && entry.stdError !== null && entry.stdError > 0) {
      z = (entry.interval[1] - entry.interval[0]) / (2 * entry.stdError);
      break;
    }
  }

  const anchor = options.anchor;
  if (anchor === undefined) {
    return result.items.map((entry) => ({
      item: entry.item,
      rating: base + perUnit * entry.strength,
      stdError: entry.stdError === null ? null : perUnit * entry.stdError,
      interval:
        entry.interval === null
          ? null
          : ([base + perUnit * entry.interval[0], base + perUnit * entry.interval[1]] as const),
      component: entry.component,
      rank: entry.rank,
      rankInterval: entry.rankInterval,
    }));
  }

  const anchorRating = finite(anchor.rating, 'anchor.rating', false);
  const pinned = result.items.find((entry) => entry.item === anchor.item);
  if (pinned === undefined) {
    throw new NotComparableError(
      `The anchor item ${JSON.stringify(anchor.item)} is not part of this fit, so there is nothing to pin the scale to. Item names are compared exactly, so check the spelling against result.items.`,
      anchor.item,
      anchor.item,
    );
  }
  return result.items.map((entry) => {
    const common = { item: entry.item, component: entry.component, rank: entry.rank, rankInterval: entry.rankInterval };
    if (entry.component !== pinned.component) {
      return { ...common, rating: null, stdError: null, interval: null };
    }
    const rating = anchorRating + perUnit * (entry.strength - pinned.strength);
    const rawError = entry.item === pinned.item ? 0 : result.stdErrorOfDifference(entry.item, pinned.item);
    const stdError = rawError === null ? null : perUnit * rawError;
    const interval =
      stdError === null || z === null ? null : ([rating - z * stdError, rating + z * stdError] as const);
    return { ...common, rating, stdError, interval };
  });
}

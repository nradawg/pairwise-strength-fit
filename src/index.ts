import {
  ConvergenceError,
  InformationMatrixError,
  InvalidComparisonError,
  NotComparableError,
  PairwiseFitError,
  SeparationError,
  TieParameterError,
} from './errors.js';
import { observedInformation, restrictToComponents, runFit } from './fit.js';
import { analyze, componentReachability, condensationOf, tabulate } from './graph.js';
import {
  componentNullBasis,
  differenceVariance,
  normalQuantile,
  pseudoInverse,
  rankIntervals,
} from './intervals.js';
import type {
  Comparison,
  FitOptions,
  FitResult,
  GraphReport,
  ItemFit,
  RankAdjustment,
  SeparationPolicy,
  TiePolicy,
} from './types.js';

const DEFAULT_MAX_ITERATIONS = 20_000;
const DEFAULT_TOLERANCE = 1e-10;
const DEFAULT_CONFIDENCE = 0.95;

interface ResolvedOptions {
  readonly ties: TiePolicy;
  readonly onSeparation: SeparationPolicy;
  readonly maxIterations: number;
  readonly tolerance: number;
  readonly confidenceLevel: number;
  readonly rankAdjustment: RankAdjustment;
}

function resolveOptions(options: FitOptions): ResolvedOptions {
  const ties = options.ties ?? 'davidson';
  if (ties !== 'davidson' && ties !== 'split' && ties !== 'drop') {
    throw new InvalidComparisonError(
      `The ties option is ${JSON.stringify(ties)}, which is not one of "davidson", "split" or "drop". The three policies produce different likelihoods and different connectivity, so there is no safe default to fall back to here.`,
    );
  }
  const onSeparation = options.onSeparation ?? 'error';
  if (onSeparation !== 'error' && onSeparation !== 'partition') {
    throw new InvalidComparisonError(
      `The onSeparation option is ${JSON.stringify(onSeparation)}, which is not one of "error" or "partition". These are the only two honest responses to a dataset with no maximum likelihood estimate, so an unrecognised value is refused rather than treated as "error".`,
    );
  }
  const rankAdjustment = options.rankAdjustment ?? 'none';
  if (rankAdjustment !== 'none' && rankAdjustment !== 'bonferroni') {
    throw new InvalidComparisonError(
      `The rankAdjustment option is ${JSON.stringify(rankAdjustment)}, which is not one of "none" or "bonferroni". The choice changes the width of every rank interval this module reports, so it is not guessed at.`,
    );
  }
  const maxIterations = options.maxIterations ?? DEFAULT_MAX_ITERATIONS;
  if (!Number.isInteger(maxIterations) || maxIterations < 1) {
    throw new InvalidComparisonError(
      `The maxIterations option is ${JSON.stringify(options.maxIterations)}, which is not a positive integer. It is the budget for the fitting loop, and a budget of zero or less would return the starting values dressed up as an estimate.`,
    );
  }
  const tolerance = options.tolerance ?? DEFAULT_TOLERANCE;
  if (typeof tolerance !== 'number' || !Number.isFinite(tolerance) || tolerance <= 0) {
    throw new InvalidComparisonError(
      `The tolerance option is ${JSON.stringify(options.tolerance)}, which is not a finite positive number. It is compared against the largest score equation residual per comparison, and a non positive or non finite value would make that comparison meaningless.`,
    );
  }
  const confidenceLevel = options.confidenceLevel ?? DEFAULT_CONFIDENCE;
  if (typeof confidenceLevel !== 'number' || !(confidenceLevel > 0) || !(confidenceLevel < 1)) {
    throw new InvalidComparisonError(
      `The confidenceLevel option is ${JSON.stringify(options.confidenceLevel)}, which is not strictly between zero and one. Pass a coverage probability such as 0.95, not a percentage and not a tail area.`,
    );
  }
  return { ties, onSeparation, maxIterations, tolerance, confidenceLevel, rankAdjustment };
}

/**
 * Connectivity and separation analysis on its own, without fitting anything.
 *
 * Useful as a gate in an ingestion pipeline: this answers whether a ranking
 * exists at all, which is a question about the shape of the comparison graph
 * and not about any number a fitter produces.
 */
export function analyzeComparisons(comparisons: readonly Comparison[], options: FitOptions = {}): GraphReport {
  const resolved = resolveOptions(options);
  return analyze(tabulate(comparisons, resolved.ties));
}

/**
 * Fit strengths, standard errors and rank intervals.
 *
 * Refuses, by default, any dataset whose maximum likelihood estimate does not
 * exist. The refusal is decided before the loop runs, from the structure of the
 * win graph, because the loop itself cannot tell the difference between
 * arriving at a maximum and climbing towards one that is not there.
 */
export function fit(comparisons: readonly Comparison[], options: FitOptions = {}): FitResult {
  const resolved = resolveOptions(options);
  const full = tabulate(comparisons, resolved.ties);
  const graph = analyze(full);
  const condensation = condensationOf(full);

  let dataset = full;
  let restricted = false;
  if (!graph.estimateExists) {
    if (resolved.onSeparation === 'error') {
      // graph.separation is always populated when the estimate does not exist.
      throw new SeparationError(graph.separation!);
    }
    dataset = restrictToComponents(full, condensation.membership);
    restricted = true;
  }

  const componentCount = condensation.groups.length;
  const state = runFit(
    dataset,
    condensation.membership,
    componentCount,
    { maxIterations: resolved.maxIterations, tolerance: resolved.tolerance },
    restricted,
  );

  const n = full.items.length;
  const dimension = n + (state.estimateNu ? 1 : 0);
  const information = observedInformation(dataset, state.beta, state.nu, state.estimateNu);
  const nullBasis = componentNullBasis(condensation.membership, componentCount, dimension);
  const covariance = pseudoInverse(information, nullBasis);

  for (let k = 0; k < n; k++) {
    const variance = covariance[k]![k]!;
    if (!Number.isFinite(variance) || variance < -1e-8) {
      throw new InformationMatrixError(
        `The estimated variance of the strength of "${full.items[k]!}" came out as ${String(variance)}. A negative or non finite variance means the point the loop stopped at is not a maximum of the log likelihood, so nothing derived from it, including the ranking, should be reported. Please report the comparison list that produced it.`,
      );
    }
  }

  const componentSizes = new Array<number>(componentCount).fill(0);
  for (const c of condensation.membership) componentSizes[c] = componentSizes[c]! + 1;

  const pairCount = (n * (n - 1)) / 2;
  const alpha = 1 - resolved.confidenceLevel;
  const shared = resolved.rankAdjustment === 'bonferroni' ? alpha / (2 * Math.max(pairCount, 1)) : alpha / 2;
  // Splitting the level across a very large field can push the tail area below
  // what a double can hold away from one, at which point the quantile is asked
  // for a probability of exactly one and complains about the confidenceLevel,
  // which is not where the caller would look for the cause.
  const z = normalQuantile(1 - Math.max(shared, 1e-15));
  // The per item interval always uses the unadjusted level. The adjustment is a
  // statement about the family of pairwise order comparisons behind the rank
  // interval, and quietly widening the strength interval too would double count
  // it in any figure that plots both.
  const zPoint = normalQuantile(1 - alpha / 2);

  const reaches = componentReachability(full, condensation);
  const rankInput = {
    membership: condensation.membership,
    componentCount,
    reaches,
    beta: state.beta,
    covariance,
    z,
  };
  const intervals = rankIntervals(rankInput);

  const order: number[] = [];
  for (const group of condensation.groups) {
    const sorted = [...group].sort((x, y) => {
      const diff = state.beta[y]! - state.beta[x]!;
      if (diff !== 0) return diff;
      return x - y;
    });
    order.push(...sorted);
  }

  const items: ItemFit[] = order.map((k, position) => {
    const component = condensation.membership[k]!;
    const alone = componentSizes[component] === 1;
    const variance = Math.max(covariance[k]![k]!, 0);
    const stdError = alone ? null : Math.sqrt(variance);
    const strength = state.beta[k]!;
    return {
      item: full.items[k]!,
      strength,
      component,
      stdError,
      interval:
        stdError === null ? null : ([strength - zPoint * stdError, strength + zPoint * stdError] as const),
      wins: full.observedWins[k]!,
      losses: full.observedLosses[k]!,
      ties: full.observedTies[k]!,
      rank: position + 1,
      rankInterval: intervals[k]!,
    };
  });

  const incomparableComponents: [number, number][] = [];
  for (let a = 0; a < componentCount; a++) {
    for (let b = a + 1; b < componentCount; b++) {
      if (!reaches[a]![b] && !reaches[b]![a]) incomparableComponents.push([a, b]);
    }
  }

  const indexOfItem = full.index;
  return {
    items,
    components: condensation.groups.map((group) => group.map((k) => full.items[k]!)),
    incomparableComponents,
    tieParameter: resolved.ties === 'davidson' ? state.nu : null,
    tieParameterAtBoundary: resolved.ties === 'davidson' && !state.estimateNu,
    iterations: state.iterations,
    residual: state.residual,
    logLikelihood: state.logLikelihood,
    graph,
    stdErrorOfDifference(a: string, b: string): number | null {
      const ia = indexOfItem.get(a);
      const ib = indexOfItem.get(b);
      if (ia === undefined || ib === undefined) {
        const missing = ia === undefined ? a : b;
        throw new NotComparableError(
          `Item ${JSON.stringify(missing)} does not appear in any comparison in this fit, so there is no strength to difference. Check the spelling against result.items, since item names are compared exactly and are never trimmed or case folded.`,
          a,
          b,
        );
      }
      const variance = differenceVariance(rankInput, ia, ib);
      return variance === null ? null : Math.sqrt(variance);
    },
  };
}

export interface WinProbability {
  /** Probability that item a beats item b. */
  readonly a: number;
  /** Probability that item b beats item a. */
  readonly b: number;
  /** Probability of a tie. Always zero when ties were not modelled explicitly. */
  readonly tie: number;
}

/**
 * Model implied outcome probabilities for a single pairing.
 *
 * Refuses across components for the same reason the rank intervals do: the two
 * strengths were centred inside different components, so their difference is
 * the difference of two numbers measured from unrelated origins, and feeding
 * that to the logistic would produce a confident probability out of nothing.
 */
export function winProbability(result: FitResult, a: string, b: string): WinProbability {
  const fitA = result.items.find((entry) => entry.item === a);
  const fitB = result.items.find((entry) => entry.item === b);
  if (fitA === undefined || fitB === undefined) {
    const missing = fitA === undefined ? a : b;
    throw new NotComparableError(
      `Item ${JSON.stringify(missing)} is not part of this fit, so no outcome probability can be computed for it. Item names are compared exactly, so check the spelling against result.items.`,
      a,
      b,
    );
  }
  if (fitA.component !== fitB.component) {
    throw new NotComparableError(
      `Items ${JSON.stringify(a)} and ${JSON.stringify(b)} are in different components of the comparison graph, so their strengths have no common origin and the model implies no probability for a match between them. The fit reports each component on its own scale precisely because the data do not connect them. Use result.incomparableComponents to see which groups are affected, and add comparisons that link them if you need this number.`,
      a,
      b,
    );
  }
  const nu = result.tieParameter ?? 0;
  const top = Math.max(fitA.strength, fitB.strength);
  const ra = Math.exp(fitA.strength - top);
  const rb = Math.exp(fitB.strength - top);
  const geometric = Math.exp((fitA.strength + fitB.strength) / 2 - top);
  const denominator = ra + rb + nu * geometric;
  return { a: ra / denominator, b: rb / denominator, tie: (nu * geometric) / denominator };
}

export {
  ConvergenceError,
  InformationMatrixError,
  InvalidComparisonError,
  NotComparableError,
  PairwiseFitError,
  SeparationError,
  TieParameterError,
};

export { toElo } from './elo.js';
export type { EloOptions, EloRating } from './elo.js';
export { comparisonsFromVerdicts, parseVerdicts } from './verdicts.js';
export type { InvalidVerdictPolicy, SkippedVerdict, VerdictOptions, VerdictReport } from './verdicts.js';

export type {
  Comparison,
  FitOptions,
  FitResult,
  GraphReport,
  ItemFit,
  RankAdjustment,
  SeparationKind,
  SeparationPolicy,
  SeparationReport,
  TiePolicy,
} from './types.js';

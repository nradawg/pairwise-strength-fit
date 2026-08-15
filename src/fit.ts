import { ConvergenceError, InformationMatrixError, TieParameterError } from './errors.js';
import type { Dataset, PairCell } from './graph.js';
import { componentNullBasis, pseudoInverse } from './intervals.js';

export interface Evaluation {
  readonly logLikelihood: number;
  /** Score equation residual for each log strength: observed score minus expected score. */
  readonly gradient: readonly number[];
  /** Derivative with respect to log of the tie parameter. */
  readonly gradientNu: number;
  /** Expected score of each item under the current parameters. */
  readonly expected: readonly number[];
  /** Expected number of ties, divided by the tie parameter. */
  readonly tieDenominator: number;
}

/** Beyond this the exponentials stop being representable, so a fit here is not a fit. */
const STRENGTH_SANITY_BOUND = 700;
const MAX_BACKTRACKS = 50;
const DIFFERENCE_STEP = 1e-5;

/**
 * Above this many parameters the Newton polish is switched off.
 *
 * A Newton step costs one dense inverse, which is cubic, and the MM iteration
 * costs one pass over the pairs. Somewhere around here the polish stops paying
 * for itself on a wall clock. See the README for what that means for a very
 * large and nearly separated dataset.
 */
const NEWTON_MAX_DIMENSION = 300;

/**
 * Log likelihood, gradient, and the two accumulators the MM update needs, all
 * from one pass over the pairs.
 *
 * The Davidson likelihood for a pair is written with the larger log strength
 * factored out of the numerator and denominator. That factoring is not an
 * optimisation. The raw form needs exp(beta) itself, which overflows once two
 * items are a few hundred log units apart, and the first thing an almost
 * separated dataset does is push two items a few hundred log units apart. An
 * overflow there produces NaN, and NaN compares false against every tolerance,
 * so the loop would run to its cap and report a result made of NaN.
 */
export function evaluate(dataset: Dataset, beta: readonly number[], nu: number): Evaluation {
  const n = dataset.items.length;
  const expected = new Array<number>(n).fill(0);
  const logNu = nu > 0 ? Math.log(nu) : Number.NEGATIVE_INFINITY;
  let tieDenominator = 0;
  let logLikelihood = 0;

  for (const cell of dataset.pairs) {
    const bi = beta[cell.i]!;
    const bj = beta[cell.j]!;
    const top = bi > bj ? bi : bj;
    const ri = Math.exp(bi - top);
    const rj = Math.exp(bj - top);
    const geometric = Math.exp((bi + bj) / 2 - top);
    const denominator = ri + rj + nu * geometric;

    logLikelihood += cell.wins * bi + cell.losses * bj - cell.total * (top + Math.log(denominator));
    if (cell.ties > 0) logLikelihood += cell.ties * (logNu + (bi + bj) / 2);

    // Each term is a probability times a count, so this stays bounded by the
    // number of comparisons no matter how extreme the strengths are.
    expected[cell.i] = expected[cell.i]! + (cell.total * (ri + 0.5 * nu * geometric)) / denominator;
    expected[cell.j] = expected[cell.j]! + (cell.total * (rj + 0.5 * nu * geometric)) / denominator;
    tieDenominator += (cell.total * geometric) / denominator;
  }

  const gradient = new Array<number>(n);
  for (let k = 0; k < n; k++) gradient[k] = dataset.score[k]! - expected[k]!;

  return {
    logLikelihood,
    gradient,
    gradientNu: dataset.modelledTieCount - nu * tieDenominator,
    expected,
    tieDenominator,
  };
}

/**
 * Keep only comparisons whose two items landed in the same strong component.
 *
 * Discarding the crossing results is not an approximation. In the limit that
 * defines the separated fit, every crossing comparison is predicted with
 * probability one and contributes nothing to the likelihood, so what is left
 * is exactly the limit of the profile likelihood. What is lost is the crossing
 * *ordering*, and that is recovered from the component graph rather than from
 * a number.
 */
export function restrictToComponents(dataset: Dataset, membership: readonly number[]): Dataset {
  const n = dataset.items.length;
  const pairs: PairCell[] = [];
  const score = new Array<number>(n).fill(0);
  const effectiveWins = new Array<number>(n).fill(0);
  const effectiveLosses = new Array<number>(n).fill(0);
  const effectiveTies = new Array<number>(n).fill(0);
  let comparisonCount = 0;
  let modelledTieCount = 0;
  let decisiveCount = 0;

  for (const cell of dataset.pairs) {
    if (membership[cell.i] !== membership[cell.j]) continue;
    pairs.push(cell);
    score[cell.i] = score[cell.i]! + cell.wins + cell.ties / 2;
    score[cell.j] = score[cell.j]! + cell.losses + cell.ties / 2;
    effectiveWins[cell.i] = effectiveWins[cell.i]! + cell.wins;
    effectiveWins[cell.j] = effectiveWins[cell.j]! + cell.losses;
    effectiveLosses[cell.i] = effectiveLosses[cell.i]! + cell.losses;
    effectiveLosses[cell.j] = effectiveLosses[cell.j]! + cell.wins;
    effectiveTies[cell.i] = effectiveTies[cell.i]! + cell.ties;
    effectiveTies[cell.j] = effectiveTies[cell.j]! + cell.ties;
    comparisonCount += cell.total;
    modelledTieCount += cell.ties;
    decisiveCount += cell.wins + cell.losses;
  }

  return {
    ...dataset,
    pairs,
    score,
    effectiveWins,
    effectiveLosses,
    effectiveTies,
    comparisonCount,
    decisiveCount,
    modelledTieCount,
  };
}

export interface FitState {
  readonly beta: readonly number[];
  readonly nu: number;
  readonly estimateNu: boolean;
  readonly iterations: number;
  readonly residual: number;
  readonly logLikelihood: number;
}

/**
 * Centre the log strengths inside each component.
 *
 * Only differences carry meaning, so the location is free and something has to
 * pin it. Centring per component rather than globally is the only choice that
 * survives partitioning: a global mean would make every reported strength
 * depend on how many items sit in components it can never be compared with.
 */
function centre(beta: number[], membership: readonly number[], componentCount: number): void {
  const sums = new Array<number>(componentCount).fill(0);
  const counts = new Array<number>(componentCount).fill(0);
  for (let k = 0; k < beta.length; k++) {
    const c = membership[k]!;
    sums[c] = sums[c]! + beta[k]!;
    counts[c] = counts[c]! + 1;
  }
  for (let k = 0; k < beta.length; k++) {
    const c = membership[k]!;
    beta[k] = beta[k]! - sums[c]! / counts[c]!;
  }
}

/**
 * Refuse a dataset whose tie parameter has no finite estimate.
 *
 * The Davidson tie parameter grows without bound when nothing is ever decided,
 * because the model can always explain more ties by claiming ties are more
 * likely. With at least one decisive result the derivative eventually turns
 * negative and the estimate is finite, which is why the test is on the count
 * of decisive results rather than on anything the loop observes.
 */
function guardTieParameter(dataset: Dataset, restricted: boolean): void {
  if (dataset.modelledTieCount === 0) return;
  if (dataset.modelledTieCount < dataset.comparisonCount) return;
  const scope = restricted
    ? ' after comparisons crossing between components were set aside'
    : '';
  throw new TieParameterError(
    `Every one of the ${dataset.comparisonCount} comparisons${scope} is a tie, so the Davidson tie parameter has no finite maximum likelihood estimate: the likelihood keeps rising as the tie propensity grows and the loop would return whatever value the iteration cap happened to stop at. The strengths themselves are fine and all equal, it is the tie parameter that is unbounded. Supply at least one decisive result, or pass ties: "split" to score each tie as half a win for each side, which has a finite fit on this input.`,
    dataset.modelledTieCount,
    dataset.comparisonCount,
  );
}

function fullGradient(dataset: Dataset, beta: readonly number[], nu: number, estimateNu: boolean): number[] {
  const evaluation = evaluate(dataset, beta, nu);
  const out = [...evaluation.gradient];
  if (estimateNu) out.push(evaluation.gradientNu);
  return out;
}

/**
 * Observed information, by central differences of the analytic gradient.
 *
 * The gradient is exact, so differencing it costs a digit or two and saves
 * deriving and maintaining a second closed form for the Davidson second
 * derivatives. The tie parameter enters on the log scale so that its row and
 * column are on the same footing as the strengths, which keeps the matrix from
 * being badly scaled when the tie propensity is small.
 */
export function observedInformation(
  dataset: Dataset,
  beta: readonly number[],
  nu: number,
  estimateNu: boolean,
): number[][] {
  const n = beta.length;
  const dimension = n + (estimateNu ? 1 : 0);
  const matrix: number[][] = Array.from({ length: dimension }, () => new Array<number>(dimension).fill(0));

  for (let k = 0; k < dimension; k++) {
    const up = [...beta];
    const down = [...beta];
    let upNu = nu;
    let downNu = nu;
    if (k < n) {
      up[k] = up[k]! + DIFFERENCE_STEP;
      down[k] = down[k]! - DIFFERENCE_STEP;
    } else {
      upNu = nu * Math.exp(DIFFERENCE_STEP);
      downNu = nu * Math.exp(-DIFFERENCE_STEP);
    }
    const gradUp = fullGradient(dataset, up, upNu, estimateNu);
    const gradDown = fullGradient(dataset, down, downNu, estimateNu);
    for (let l = 0; l < dimension; l++) {
      matrix[k]![l] = -(gradUp[l]! - gradDown[l]!) / (2 * DIFFERENCE_STEP);
    }
  }

  // Central differences of a gradient are only symmetric up to rounding, and an
  // asymmetric matrix would make the covariance depend on which triangle the
  // solver happened to read.
  for (let k = 0; k < dimension; k++) {
    for (let l = k + 1; l < dimension; l++) {
      const mean = (matrix[k]![l]! + matrix[l]![k]!) / 2;
      matrix[k]![l] = mean;
      matrix[l]![k] = mean;
    }
  }
  return matrix;
}

export interface FitSettings {
  readonly maxIterations: number;
  readonly tolerance: number;
}

/**
 * Newton direction on the identified subspace, or null when it is unavailable.
 *
 * The information matrix is singular by construction, since shifting a whole
 * component leaves the likelihood alone, so this uses the same pseudo-inverse
 * the standard errors use. That is not a coincidence worth hiding: the step
 * has to live in exactly the subspace the parameters are identified in, and
 * anything that inverts the matrix by dropping a reference item instead
 * silently picks a different subspace when the data are partitioned.
 */
function newtonDirection(
  dataset: Dataset,
  beta: readonly number[],
  nu: number,
  estimateNu: boolean,
  membership: readonly number[],
  componentCount: number,
  gradient: readonly number[],
): { step: number[]; stepNu: number } | null {
  const n = beta.length;
  const dimension = n + (estimateNu ? 1 : 0);
  if (dimension > NEWTON_MAX_DIMENSION) return null;
  let inverse: number[][];
  try {
    const information = observedInformation(dataset, beta, nu, estimateNu);
    inverse = pseudoInverse(information, componentNullBasis(membership, componentCount, dimension));
  } catch (error) {
    if (error instanceof InformationMatrixError) return null;
    throw error;
  }
  const direction = new Array<number>(dimension).fill(0);
  for (let r = 0; r < dimension; r++) {
    let sum = 0;
    for (let c = 0; c < dimension; c++) sum += inverse[r]![c]! * gradient[c]!;
    if (!Number.isFinite(sum)) return null;
    direction[r] = sum;
  }
  return { step: direction.slice(0, n), stepNu: estimateNu ? direction[n]! : 0 };
}

/**
 * MM with a Newton polish, both under the same backtracking line search.
 *
 * The multiplicative update is Hunter's MM iteration generalised to the
 * Davidson denominator. It is safe and it never diverges, but its convergence
 * is linear and the rate degrades exactly as a dataset approaches separation,
 * which is the neighbourhood this package spends all its time in. A dataset
 * with one item at ten wins and one loss takes tens of thousands of MM steps
 * to settle and a handful of Newton steps.
 *
 * So each iteration tries the Newton direction first and falls back to MM when
 * the line search cannot make it work. Neither direction is ever taken on
 * faith: a step is accepted only if the log likelihood holds up under it, which
 * is what keeps a bad Hessian from turning into a bad answer. See the comment
 * on `slack` below for what "holds up" has to mean in double precision.
 */
export function runFit(
  dataset: Dataset,
  membership: readonly number[],
  componentCount: number,
  settings: FitSettings,
  restricted: boolean,
): FitState {
  guardTieParameter(dataset, restricted);

  const n = dataset.items.length;
  const estimateNu = dataset.modelledTieCount > 0;
  const beta = new Array<number>(n).fill(0);

  // Method of moments start: with all strengths equal the modelled tie rate is
  // nu / (2 + nu), so inverting the observed rate lands close to the answer and
  // keeps the first few steps away from the boundary at zero.
  const tieRate = estimateNu ? dataset.modelledTieCount / dataset.comparisonCount : 0;
  let nu = estimateNu ? (2 * tieRate) / (1 - tieRate) : 0;

  let current = evaluate(dataset, beta, nu);
  let iterations = 0;
  let residual = residualOf(current, dataset.comparisonCount, estimateNu);

  let bestResidual = residual;
  let bestBeta = [...beta];
  let bestNu = nu;
  let stalls = 0;

  /**
   * A step is accepted when the log likelihood does not fall by more than the
   * rounding error already present in the value.
   *
   * Demanding a strict increase looks safer and is not. Near the maximum the
   * gain from a Newton step is quadratic in the gradient, so once the gradient
   * reaches the square root of machine epsilon the gain sinks below the last
   * bit of the log likelihood and every further step is rejected. That puts a
   * floor of roughly 1e-8 on the achievable gradient, which is millions of
   * times worse than the arithmetic can actually do, purely because of how the
   * acceptance test was written. The slack below is at the rounding level, so
   * it cannot let the iteration wander anywhere real.
   */
  const slack = (value: number): number => 8 * Number.EPSILON * Math.max(Math.abs(value), 1);

  const tryDirection = (step: readonly number[], stepNu: number): boolean => {
    let scale = 1;
    for (let attempt = 0; attempt < MAX_BACKTRACKS; attempt++) {
      const candidate = new Array<number>(n);
      for (let k = 0; k < n; k++) candidate[k] = beta[k]! + scale * step[k]!;
      const candidateNu = estimateNu ? nu * Math.exp(scale * stepNu) : 0;
      const evaluation = evaluate(dataset, candidate, candidateNu);
      if (
        Number.isFinite(evaluation.logLikelihood) &&
        evaluation.logLikelihood >= current.logLikelihood - slack(current.logLikelihood)
      ) {
        for (let k = 0; k < n; k++) beta[k] = candidate[k]!;
        nu = candidateNu;
        centre(beta, membership, componentCount);
        current = evaluate(dataset, beta, nu);
        residual = residualOf(current, dataset.comparisonCount, estimateNu);
        return true;
      }
      scale /= 2;
    }
    return false;
  };

  /**
   * Keep the best point seen and stop once several iterations in a row fail to
   * shrink the residual. Without this the loop can spend its whole budget
   * shuffling the last bits of the mantissa around, and then report a
   * convergence failure for a fit that was already as good as it will get.
   */
  const record = (before: number): boolean => {
    if (residual < bestResidual) {
      bestResidual = residual;
      bestBeta = [...beta];
      bestNu = nu;
    }
    if (residual < before) {
      stalls = 0;
      return true;
    }
    stalls++;
    return stalls < 4;
  };

  while (residual > settings.tolerance && iterations < settings.maxIterations) {
    iterations++;
    const before = residual;

    const gradient = [...current.gradient];
    if (estimateNu) gradient.push(current.gradientNu);
    const newton = newtonDirection(dataset, beta, nu, estimateNu, membership, componentCount, gradient);
    if (newton !== null && tryDirection(newton.step, newton.stepNu)) {
      if (!record(before)) break;
      continue;
    }

    const step = new Array<number>(n).fill(0);
    for (let k = 0; k < n; k++) {
      const expected = current.expected[k]!;
      if (expected === 0) continue;
      const observed = dataset.score[k]!;
      if (observed === 0) {
        // An item with comparisons but no wins and no ties inside its own
        // component cannot happen once the connectivity check has passed, so
        // reaching here means the guard and the likelihood have drifted apart.
        throw new ConvergenceError(
          `Item "${dataset.items[k]!}" has comparisons but no wins and no ties within its own component, so its log strength has no finite maximiser and the connectivity guard should have refused this dataset before fitting began. This is a bug in pairwise-strength-fit rather than a problem with the input. Please report the comparison list that produced it.`,
          iterations,
          residual,
          settings.tolerance,
        );
      }
      step[k] = Math.log(observed / expected);
    }
    const stepNu = estimateNu
      ? Math.log(dataset.modelledTieCount / current.tieDenominator) - Math.log(nu)
      : 0;

    // No direction could hold the log likelihood at any step length, which
    // means double precision has run out. Whether that is close enough is the
    // residual test's decision, not this loop's.
    if (!tryDirection(step, stepNu)) break;
    if (!record(before)) break;
  }

  // Because the acceptance test tolerates a rounding sized decrease, the last
  // iterate is not automatically the best one. Report the best.
  if (bestResidual < residual) {
    for (let k = 0; k < n; k++) beta[k] = bestBeta[k]!;
    nu = bestNu;
    current = evaluate(dataset, beta, nu);
    residual = bestResidual;
  }

  if (residual > settings.tolerance) {
    throw new ConvergenceError(
      `The fit stopped after ${iterations} iterations with a largest score equation residual of ${residual.toExponential(3)} per comparison, above the tolerance of ${settings.tolerance.toExponential(3)}. The residual is measured on the derivative of the log likelihood rather than on how far the parameters moved, because a run that is climbing towards an unbounded maximum also stops moving and would pass a movement test. Either raise maxIterations, relax tolerance, or check the diagnostics on the thrown error for a dataset that is close to separated.`,
      iterations,
      residual,
      settings.tolerance,
    );
  }

  for (let k = 0; k < n; k++) {
    const value = beta[k]!;
    if (!Number.isFinite(value) || Math.abs(value) > STRENGTH_SANITY_BOUND) {
      throw new ConvergenceError(
        `The fitted log strength for "${dataset.items[k]!}" came out as ${String(value)}, which is outside the range where the model arithmetic is meaningful. The connectivity guard passed, so this points at a dataset that is numerically separated even though it is formally identified, for example one item with thousands of wins and a single loss. Add data on that item or apply a penalty before fitting.`,
        iterations,
        residual,
        settings.tolerance,
      );
    }
  }

  return { beta, nu, estimateNu, iterations, residual, logLikelihood: current.logLikelihood };
}

function residualOf(evaluation: Evaluation, comparisonCount: number, estimateNu: boolean): number {
  let worst = 0;
  for (const g of evaluation.gradient) {
    const size = Math.abs(g);
    if (!Number.isFinite(size)) return Number.POSITIVE_INFINITY;
    if (size > worst) worst = size;
  }
  if (estimateNu) {
    const size = Math.abs(evaluation.gradientNu);
    if (!Number.isFinite(size)) return Number.POSITIVE_INFINITY;
    if (size > worst) worst = size;
  }
  // Scaled by the comparison count so the tolerance means the same thing for a
  // fifty game season and a fifty thousand vote arena. The floor of one covers
  // the partitioned case where every comparison crossed between components and
  // nothing is left to fit, where the residual is genuinely zero rather than
  // the zero over zero that a bare division would produce.
  return worst / Math.max(comparisonCount, 1);
}

import { InformationMatrixError } from './errors.js';

const PIVOT_TOLERANCE = 1e-11;

/**
 * Two sided standard normal quantile, Acklam's rational approximation.
 *
 * Written out rather than pulled from a dependency because the whole package
 * is dependency free, and refined no further because the approximation is
 * accurate to about 1.15e-9 in absolute terms, which is several orders below
 * the error already present in a normal approximation to a rank interval.
 */
export function normalQuantile(p: number): number {
  if (!(p > 0 && p < 1)) {
    throw new InformationMatrixError(
      `A normal quantile was requested at p = ${String(p)}, which is not strictly between zero and one. This comes from a confidenceLevel that is not a probability in the open interval (0, 1). Pass something like 0.95.`,
    );
  }
  const a1 = -3.969683028665376e1;
  const a2 = 2.209460984245205e2;
  const a3 = -2.759285104469687e2;
  const a4 = 1.38357751867269e2;
  const a5 = -3.066479806614716e1;
  const a6 = 2.506628277459239;
  const b1 = -5.447609879822406e1;
  const b2 = 1.615858368580409e2;
  const b3 = -1.556989798598866e2;
  const b4 = 6.680131188771972e1;
  const b5 = -1.328068155288572e1;
  const c1 = -7.784894002430293e-3;
  const c2 = -3.223964580411365e-1;
  const c3 = -2.400758277161838;
  const c4 = -2.549732539343734;
  const c5 = 4.374664141464968;
  const c6 = 2.938163982698783;
  const d1 = 7.784695709041462e-3;
  const d2 = 3.224671290700398e-1;
  const d3 = 2.445134137142996;
  const d4 = 3.754408661907416;
  const low = 0.02425;

  if (p < low) {
    const q = Math.sqrt(-2 * Math.log(p));
    return (
      (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
      ((((d1 * q + d2) * q + d3) * q + d4) * q + 1)
    );
  }
  if (p <= 1 - low) {
    const q = p - 0.5;
    const r = q * q;
    return (
      ((((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q) /
      (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1)
    );
  }
  const q = Math.sqrt(-2 * Math.log(1 - p));
  return -(
    (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
    ((((d1 * q + d2) * q + d3) * q + d4) * q + 1)
  );
}

function invert(matrix: readonly (readonly number[])[]): number[][] {
  const n = matrix.length;
  let scale = 0;
  for (const row of matrix) for (const value of row) if (Math.abs(value) > scale) scale = Math.abs(value);
  const floor = PIVOT_TOLERANCE * Math.max(scale, 1);

  const work: number[][] = matrix.map((row, r) => {
    const extended = new Array<number>(2 * n).fill(0);
    for (let c = 0; c < n; c++) extended[c] = row[c]!;
    extended[n + r] = 1;
    return extended;
  });

  for (let col = 0; col < n; col++) {
    let pivot = col;
    let best = Math.abs(work[col]![col]!);
    for (let r = col + 1; r < n; r++) {
      const size = Math.abs(work[r]![col]!);
      if (size > best) {
        best = size;
        pivot = r;
      }
    }
    if (!Number.isFinite(best) || best <= floor) {
      throw new InformationMatrixError(
        `The observed information matrix is singular on the subspace where the strengths are identified, so no standard error or confidence interval can be reported. This means the log likelihood is flat in some direction that the connectivity guard did not account for, which should not happen for a dataset that reached this point. Please report the comparison list that produced it.`,
      );
    }
    if (pivot !== col) {
      const swap = work[col]!;
      work[col] = work[pivot]!;
      work[pivot] = swap;
    }
    const pivotRow = work[col]!;
    const pivotValue = pivotRow[col]!;
    for (let c = 0; c < 2 * n; c++) pivotRow[c] = pivotRow[c]! / pivotValue;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = work[r]![col]!;
      if (factor === 0) continue;
      const row = work[r]!;
      for (let c = 0; c < 2 * n; c++) row[c] = row[c]! - factor * pivotRow[c]!;
    }
  }

  return work.map((row) => row.slice(n));
}

/**
 * Moore-Penrose inverse of the information matrix, given its null space.
 *
 * The null space is known exactly rather than discovered numerically: shifting
 * every strength inside one component by a constant changes nothing, so each
 * component indicator is an exact null vector. Adding kappa times the
 * projector onto that space makes the matrix invertible without touching the
 * identified directions, and subtracting the same projector back out afterwards
 * recovers the pseudo-inverse exactly.
 *
 * Getting this wrong is the quiet version of the whole separation problem. A
 * solver handed only the single all-ones vector, as if the parameters were
 * always one connected block, returns small finite variances for differences
 * between items in different components, and those differences are not
 * estimable at all.
 */
export function pseudoInverse(
  information: readonly (readonly number[])[],
  nullBasis: readonly (readonly number[])[],
): number[][] {
  const dimension = information.length;
  let trace = 0;
  for (let k = 0; k < dimension; k++) trace += information[k]![k]!;
  const kappa = Math.max(trace / Math.max(dimension, 1), 1);

  const augmented: number[][] = information.map((row) => [...row]);
  for (const vector of nullBasis) {
    for (let r = 0; r < dimension; r++) {
      const vr = vector[r]!;
      if (vr === 0) continue;
      for (let c = 0; c < dimension; c++) {
        const vc = vector[c]!;
        if (vc === 0) continue;
        augmented[r]![c] = augmented[r]![c]! + kappa * vr * vc;
      }
    }
  }

  const inverse = invert(augmented);
  for (const vector of nullBasis) {
    for (let r = 0; r < dimension; r++) {
      const vr = vector[r]!;
      if (vr === 0) continue;
      for (let c = 0; c < dimension; c++) {
        const vc = vector[c]!;
        if (vc === 0) continue;
        inverse[r]![c] = inverse[r]![c]! - (vr * vc) / kappa;
      }
    }
  }
  return inverse;
}

/** Orthonormal indicator of each component, padded to the full parameter length. */
export function componentNullBasis(
  membership: readonly number[],
  componentCount: number,
  dimension: number,
): number[][] {
  const sizes = new Array<number>(componentCount).fill(0);
  for (const c of membership) sizes[c] = sizes[c]! + 1;
  const basis: number[][] = [];
  for (let c = 0; c < componentCount; c++) {
    const vector = new Array<number>(dimension).fill(0);
    const norm = Math.sqrt(sizes[c]!);
    for (let k = 0; k < membership.length; k++) if (membership[k] === c) vector[k] = 1 / norm;
    basis.push(vector);
  }
  return basis;
}

export interface RankInput {
  readonly membership: readonly number[];
  readonly componentCount: number;
  readonly reaches: readonly (readonly boolean[])[];
  readonly beta: readonly number[];
  readonly covariance: readonly (readonly number[])[];
  readonly z: number;
}

/** Variance of the difference of two log strengths, or null when unidentified. */
export function differenceVariance(input: RankInput, i: number, j: number): number | null {
  if (input.membership[i] !== input.membership[j]) return null;
  const cov = input.covariance;
  const value = cov[i]![i]! + cov[j]![j]! - 2 * cov[i]![j]!;
  return value > 0 ? value : 0;
}

/**
 * Best and worst rank not ruled out, for every item.
 *
 * Two very different reasons widen an interval and both belong in it. Inside a
 * component the order of two items is uncertain when their difference is not
 * significant at the requested level. Across components it is not uncertain,
 * it is undefined: if neither component dominates the other in the win graph
 * then nothing in the data orders them, and the honest output is a wider
 * interval rather than a point rank produced by the sort.
 */
export function rankIntervals(input: RankInput): [number, number][] {
  const n = input.membership.length;
  const out: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    let above = 0;
    let below = 0;
    const ci = input.membership[i]!;
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const cj = input.membership[j]!;
      if (ci === cj) {
        const variance = differenceVariance(input, i, j);
        const halfWidth = input.z * Math.sqrt(variance ?? 0);
        const gap = input.beta[j]! - input.beta[i]!;
        if (gap > halfWidth) above++;
        else if (-gap > halfWidth) below++;
        continue;
      }
      if (input.reaches[cj]![ci]) above++;
      else if (input.reaches[ci]![cj]) below++;
    }
    out.push([1 + above, n - below]);
  }
  return out;
}

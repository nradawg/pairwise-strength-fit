import type { SeparationReport } from './types.js';

/** Base class for every error this module raises. */
export class PairwiseFitError extends Error {
  constructor(message: string) {
    super(message);
    this.name = new.target.name;
    // Consumers that transpile to ES5 lose the prototype chain when a builtin
    // is subclassed, and `instanceof PairwiseFitError` then silently returns
    // false. Callers are expected to branch on these classes, so a false
    // negative here turns a handled refusal into an unhandled crash.
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

/** The input is not a well formed list of comparisons. */
export class InvalidComparisonError extends PairwiseFitError {
  /** Position in the input array, or null for whole-input problems. */
  readonly index: number | null;

  constructor(message: string, index: number | null = null) {
    super(message);
    this.index = index;
  }
}

/**
 * The maximum likelihood estimate does not exist for this dataset.
 *
 * This is not a numerical problem and raising the iteration cap does not help.
 * The likelihood has no interior maximum, so there is no finite answer to
 * return and any number that comes back from a loop is an artifact of where it
 * was stopped.
 */
export class SeparationError extends PairwiseFitError {
  readonly report: SeparationReport;

  constructor(report: SeparationReport) {
    super(report.explanation);
    this.report = report;
  }
}

/** The Davidson tie parameter has no finite maximum likelihood estimate. */
export class TieParameterError extends PairwiseFitError {
  readonly tieCount: number;
  readonly comparisonCount: number;

  constructor(message: string, tieCount: number, comparisonCount: number) {
    super(message);
    this.tieCount = tieCount;
    this.comparisonCount = comparisonCount;
  }
}

/** The iteration ran out of budget, or produced values that cannot be a maximum. */
export class ConvergenceError extends PairwiseFitError {
  readonly iterations: number;
  readonly residual: number;
  readonly tolerance: number;

  constructor(message: string, iterations: number, residual: number, tolerance: number) {
    super(message);
    this.iterations = iterations;
    this.residual = residual;
    this.tolerance = tolerance;
  }
}

/**
 * The observed information matrix could not be inverted on the identified
 * subspace, so no standard error or interval can be reported.
 */
export class InformationMatrixError extends PairwiseFitError {}

/** A question was asked about two items whose relative strength is not identified. */
export class NotComparableError extends PairwiseFitError {
  readonly a: string;
  readonly b: string;

  constructor(message: string, a: string, b: string) {
    super(message);
    this.a = a;
    this.b = b;
  }
}

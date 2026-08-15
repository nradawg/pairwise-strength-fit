/**
 * One observed comparison between two items.
 *
 * `outcome` is stated relative to the pair, not as a winner name, because a
 * winner field has to encode "nobody" somehow and every encoding of that
 * (null, empty string, the string "tie") collides with a legal item name.
 */
export interface Comparison {
  readonly a: string;
  readonly b: string;
  readonly outcome: 'a' | 'b' | 'tie';
  /** How many times this exact result was observed. Defaults to 1. */
  readonly count?: number;
}

/**
 * How a tie is folded into the likelihood.
 *
 * - `davidson` fits an explicit tie propensity parameter (Davidson 1970).
 * - `split` credits half a win to each side and fits plain Bradley-Terry.
 * - `drop` discards ties before anything else happens, including before the
 *   connectivity analysis. Two items whose only meeting was a tie are then
 *   genuinely uncompared, and this module says so rather than pretending.
 */
export type TiePolicy = 'davidson' | 'split' | 'drop';

/** What to do when the maximum likelihood estimate does not exist. */
export type SeparationPolicy = 'error' | 'partition';

/** Multiplicity handling for the pairwise tests behind the rank intervals. */
export type RankAdjustment = 'none' | 'bonferroni';

export interface FitOptions {
  /** Default `davidson`. */
  readonly ties?: TiePolicy;
  /** Default `error`. */
  readonly onSeparation?: SeparationPolicy;
  /** Default 20000. */
  readonly maxIterations?: number;
  /**
   * Stopping rule on the largest absolute score-equation residual divided by
   * the total number of comparisons. Default 1e-10. This is deliberately not a
   * rule about how far the parameters moved: see the README.
   */
  readonly tolerance?: number;
  /** Two sided coverage for strength and rank intervals. Default 0.95. */
  readonly confidenceLevel?: number;
  /** Default `none`. */
  readonly rankAdjustment?: RankAdjustment;
}

/**
 * Why the maximum likelihood estimate does not exist for a dataset.
 *
 * `complete` names at least one item that never failed to win (or never won).
 * `quasi-complete` is the group version: no single item is undefeated but some
 * set of items beat everything outside it. `disconnected` means two sets of
 * items were never compared at all, in either direction.
 */
export type SeparationKind = 'disconnected' | 'complete' | 'quasi-complete';

export interface SeparationReport {
  readonly kind: SeparationKind;
  /** Items with at least one comparison, no losses and no ties. */
  readonly undefeated: readonly string[];
  /** Items with at least one comparison, no wins and no ties. */
  readonly winless: readonly string[];
  /**
   * A witnessing partition for `complete` and `quasi-complete`: every
   * comparison between `above` and `below` was won by a member of `above`.
   * Null for `disconnected`, where no such partition exists because there are
   * no comparisons across the split at all.
   */
  readonly witness: { readonly above: readonly string[]; readonly below: readonly string[] } | null;
  /** For `disconnected`, the uncompared groups. Otherwise the strong components in dominance order. */
  readonly groups: readonly (readonly string[])[];
  /** Human readable explanation, the same text carried by `SeparationError`. */
  readonly explanation: string;
}

export interface GraphReport {
  readonly items: readonly string[];
  /** Comparisons remaining after the tie policy has been applied. */
  readonly comparisonCount: number;
  readonly decisiveCount: number;
  readonly tieCount: number;
  /** Ties discarded by `ties: 'drop'`. Zero under the other policies. */
  readonly discardedTieCount: number;
  /** Connected components of the undirected comparison graph. */
  readonly weakComponents: readonly (readonly string[])[];
  /**
   * Strongly connected components of the win digraph, in dominance order:
   * every comparison between an earlier component and a later one was won by
   * the earlier one. A single component means the estimate exists.
   */
  readonly strongComponents: readonly (readonly string[])[];
  /** True when the win digraph is strongly connected, which is Ford's condition. */
  readonly estimateExists: boolean;
  readonly separation: SeparationReport | null;
}

export interface ItemFit {
  readonly item: string;
  /**
   * Log strength, centred to sum to zero within the item's component. Only
   * differences within a component carry meaning; across components there is
   * no shared origin, which is exactly why `stdErrorOfDifference` refuses.
   */
  readonly strength: number;
  /** Index into `FitResult.components`. */
  readonly component: number;
  /**
   * Standard error of `strength` under the sum-to-zero constraint, or null for
   * an item that is alone in its component, where the value is fixed by the
   * constraint rather than estimated.
   */
  readonly stdError: number | null;
  readonly interval: readonly [number, number] | null;
  /** Observed counts, before any tie policy rewrote them. */
  readonly wins: number;
  readonly losses: number;
  readonly ties: number;
  /** Position in the returned ordering. Presentation only: see `rankInterval`. */
  readonly rank: number;
  /**
   * The defensible claim: the best and worst rank not ruled out. Pairs that are
   * merely uncertain and pairs that are unidentified both widen this, and the
   * two reasons are separated by `FitResult.incomparableComponents`.
   */
  readonly rankInterval: readonly [number, number];
}

export interface FitResult {
  /** Sorted by component dominance order, then by strength descending. */
  readonly items: readonly ItemFit[];
  /** Item groups, in the same dominance order as `GraphReport.strongComponents`. */
  readonly components: readonly (readonly string[])[];
  /**
   * Pairs of component indexes whose relative order is not identified by the
   * data. Empty for a dataset that passed the connectivity check.
   */
  readonly incomparableComponents: readonly (readonly [number, number])[];
  /** Davidson tie propensity, or null when ties were not modelled explicitly. */
  readonly tieParameter: number | null;
  /**
   * True when `ties: 'davidson'` was requested but the data contain no ties, so
   * the tie parameter sits at zero, on the edge of the parameter space, and has
   * no usable standard error.
   */
  readonly tieParameterAtBoundary: boolean;
  readonly iterations: number;
  /** Largest absolute score-equation residual divided by the comparison count. */
  readonly residual: number;
  readonly logLikelihood: number;
  readonly graph: GraphReport;
  /**
   * Standard error of `strength(a) - strength(b)`, or null when the two items
   * are in different components and the difference is not identified.
   */
  stdErrorOfDifference(a: string, b: string): number | null;
}

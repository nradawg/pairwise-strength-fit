import { InvalidComparisonError } from './errors.js';
import type { Comparison, GraphReport, SeparationKind, SeparationReport, TiePolicy } from './types.js';

/**
 * One unordered pair of items with the counts the fitter actually uses.
 *
 * `wins`, `losses` and `ties` are effective counts: the tie policy has already
 * been applied, so `ties: 'split'` shows up here as half a win on each side and
 * `ties: 'drop'` shows up as the pair having fewer comparisons, or as the pair
 * being absent entirely. Keeping the policy in one place matters more than it
 * looks: the connectivity analysis below runs on these cells, so it can never
 * disagree with the likelihood about which comparisons exist.
 */
export interface PairCell {
  readonly i: number;
  readonly j: number;
  readonly wins: number;
  readonly losses: number;
  readonly ties: number;
  readonly total: number;
}

export interface Dataset {
  readonly items: readonly string[];
  readonly index: ReadonlyMap<string, number>;
  readonly pairs: readonly PairCell[];
  /** W_i + T_i / 2, the sufficient statistic for the log strength of item i. */
  readonly score: readonly number[];
  readonly effectiveWins: readonly number[];
  readonly effectiveLosses: readonly number[];
  readonly effectiveTies: readonly number[];
  readonly observedWins: readonly number[];
  readonly observedLosses: readonly number[];
  readonly observedTies: readonly number[];
  readonly comparisonCount: number;
  readonly decisiveCount: number;
  readonly observedTieCount: number;
  readonly modelledTieCount: number;
  readonly discardedTieCount: number;
  readonly tiePolicy: TiePolicy;
}

const MAX_NAMES_IN_MESSAGE = 8;
const MAX_GROUPS_IN_MESSAGE = 4;

function formatItems(names: readonly string[]): string {
  if (names.length === 0) return '(none)';
  if (names.length <= MAX_NAMES_IN_MESSAGE) return names.join(', ');
  return `${names.slice(0, MAX_NAMES_IN_MESSAGE).join(', ')} and ${names.length - MAX_NAMES_IN_MESSAGE} more`;
}

function plural(n: number, one: string, many: string): string {
  return n === 1 ? one : many;
}

function pairKey(i: number, j: number): string {
  return `${i}:${j}`;
}

/**
 * Turn a list of comparisons into per-pair counts, rejecting anything
 * ambiguous. Every check here exists because the alternative is a silent
 * reinterpretation of the caller's data.
 */
export function tabulate(comparisons: readonly Comparison[], tiePolicy: TiePolicy): Dataset {
  if (!Array.isArray(comparisons)) {
    throw new InvalidComparisonError(
      'The comparisons argument must be an array of comparison objects, but it was not an array. Pass an array such as [{ a: "alpha", b: "beta", outcome: "a" }], since there is no sensible reading of any other shape.',
    );
  }
  if (comparisons.length === 0) {
    throw new InvalidComparisonError(
      'The comparisons array is empty, so there is nothing to fit and no ranking exists. An empty fit would have to return either an arbitrary order or a list of equal strengths, and both read as a result when they are not. Supply at least one comparison.',
    );
  }

  const items: string[] = [];
  const index = new Map<string, number>();
  const cells = new Map<string, { i: number; j: number; wins: number; losses: number; ties: number }>();
  const observedWins: number[] = [];
  const observedLosses: number[] = [];
  const observedTies: number[] = [];

  const intern = (name: string): number => {
    const existing = index.get(name);
    if (existing !== undefined) return existing;
    const next = items.length;
    items.push(name);
    index.set(name, next);
    observedWins.push(0);
    observedLosses.push(0);
    observedTies.push(0);
    return next;
  };

  let observedTieCount = 0;
  let decisiveCount = 0;

  for (let k = 0; k < comparisons.length; k++) {
    const c = comparisons[k];
    if (c === null || typeof c !== 'object') {
      throw new InvalidComparisonError(
        `Comparison at index ${k} is not an object. Every entry must be an object with the fields a, b and outcome, because a fit built from partly unreadable input would silently drop results and report a ranking based on fewer comparisons than the caller supplied.`,
        k,
      );
    }
    const { a, b, outcome } = c;
    if (typeof a !== 'string' || a.length === 0) {
      throw new InvalidComparisonError(
        `Comparison at index ${k} has an item name "a" that is not a non-empty string. Item names are the identity of a row in the ranking, so an empty or non-string name would either collide with another item or create a phantom one. Supply a stable string id.`,
        k,
      );
    }
    if (typeof b !== 'string' || b.length === 0) {
      throw new InvalidComparisonError(
        `Comparison at index ${k} has an item name "b" that is not a non-empty string. Item names are the identity of a row in the ranking, so an empty or non-string name would either collide with another item or create a phantom one. Supply a stable string id.`,
        k,
      );
    }
    if (a === b) {
      throw new InvalidComparisonError(
        `Comparison at index ${k} compares "${a}" against itself. A self comparison carries no information about relative strength, but it does add to the denominator of every rate this module reports, so accepting it would quietly change the fit and the diagnostics. Remove it from the input.`,
        k,
      );
    }
    if (outcome !== 'a' && outcome !== 'b' && outcome !== 'tie') {
      throw new InvalidComparisonError(
        `Comparison at index ${k} has outcome ${JSON.stringify(outcome)}, which is not one of "a", "b" or "tie". Guessing at an unknown outcome would decide a result the caller never recorded, so this is refused. Map your own encoding to one of the three values before calling.`,
        k,
      );
    }
    const rawCount = c.count;
    let count = 1;
    if (rawCount !== undefined) {
      if (typeof rawCount !== 'number' || !Number.isInteger(rawCount) || rawCount < 1) {
        throw new InvalidComparisonError(
          `Comparison at index ${k} has count ${JSON.stringify(rawCount)}, which is not a positive integer. The count is a number of observed repetitions and it enters the likelihood as a multiplicity, so a fractional or negative value would produce a likelihood that is not the likelihood of any dataset. Use a positive integer, or split the entry into separate comparisons.`,
          k,
        );
      }
      count = rawCount;
    }

    const ia = intern(a);
    const ib = intern(b);
    const lo = ia < ib ? ia : ib;
    const hi = ia < ib ? ib : ia;
    const key = pairKey(lo, hi);
    let cell = cells.get(key);
    if (cell === undefined) {
      cell = { i: lo, j: hi, wins: 0, losses: 0, ties: 0 };
      cells.set(key, cell);
    }

    if (outcome === 'tie') {
      observedTieCount += count;
      observedTies[ia] = observedTies[ia]! + count;
      observedTies[ib] = observedTies[ib]! + count;
      if (tiePolicy === 'davidson') {
        cell.ties += count;
      } else if (tiePolicy === 'split') {
        // Half a win to each side. This is not just a scoring convention: it is
        // what makes the pair an edge in both directions below, which is the
        // whole reason a tie can rescue an otherwise separated dataset.
        cell.wins += count / 2;
        cell.losses += count / 2;
      }
      // Under 'drop' the tie contributes nothing at all, here or in the graph.
      continue;
    }

    decisiveCount += count;
    const winner = outcome === 'a' ? ia : ib;
    const loser = outcome === 'a' ? ib : ia;
    observedWins[winner] = observedWins[winner]! + count;
    observedLosses[loser] = observedLosses[loser]! + count;
    if (winner === lo) cell.wins += count;
    else cell.losses += count;
  }

  const pairs: PairCell[] = [];
  const score = items.map(() => 0);
  const effectiveWins = items.map(() => 0);
  const effectiveLosses = items.map(() => 0);
  const effectiveTies = items.map(() => 0);
  let comparisonCount = 0;
  let modelledTieCount = 0;

  for (const cell of cells.values()) {
    const total = cell.wins + cell.losses + cell.ties;
    // A pair whose only results were dropped ties is not a pair any more. It
    // must vanish from the graph too, otherwise the connectivity check would
    // certify a link the likelihood knows nothing about.
    if (total === 0) continue;
    pairs.push({ i: cell.i, j: cell.j, wins: cell.wins, losses: cell.losses, ties: cell.ties, total });
    score[cell.i] = score[cell.i]! + cell.wins + cell.ties / 2;
    score[cell.j] = score[cell.j]! + cell.losses + cell.ties / 2;
    effectiveWins[cell.i] = effectiveWins[cell.i]! + cell.wins;
    effectiveWins[cell.j] = effectiveWins[cell.j]! + cell.losses;
    effectiveLosses[cell.i] = effectiveLosses[cell.i]! + cell.losses;
    effectiveLosses[cell.j] = effectiveLosses[cell.j]! + cell.wins;
    effectiveTies[cell.i] = effectiveTies[cell.i]! + cell.ties;
    effectiveTies[cell.j] = effectiveTies[cell.j]! + cell.ties;
    comparisonCount += total;
    modelledTieCount += cell.ties;
  }

  // No item-count check is needed here. Self comparisons are already refused,
  // so any accepted comparison introduces two distinct items, and a dataset
  // where every pair was emptied by the tie policy falls out below as a graph
  // of isolated items, which the connectivity report describes far better than
  // a count ever could.
  return {
    items,
    index,
    pairs,
    score,
    effectiveWins,
    effectiveLosses,
    effectiveTies,
    observedWins,
    observedLosses,
    observedTies,
    comparisonCount,
    decisiveCount,
    observedTieCount,
    modelledTieCount,
    discardedTieCount: tiePolicy === 'drop' ? observedTieCount : 0,
    tiePolicy,
  };
}

/** Connected components of the undirected comparison graph, via union find. */
function weakComponents(n: number, pairs: readonly PairCell[]): number[][] {
  const parent = Array.from({ length: n }, (_unused, k) => k);
  const find = (x: number): number => {
    let root = x;
    while (parent[root]! !== root) root = parent[root]!;
    let walk = x;
    while (parent[walk]! !== root) {
      const next = parent[walk]!;
      parent[walk] = root;
      walk = next;
    }
    return root;
  };
  for (const cell of pairs) {
    const ra = find(cell.i);
    const rb = find(cell.j);
    if (ra !== rb) parent[ra] = rb;
  }
  const buckets = new Map<number, number[]>();
  for (let k = 0; k < n; k++) {
    const root = find(k);
    const bucket = buckets.get(root);
    if (bucket === undefined) buckets.set(root, [k]);
    else bucket.push(k);
  }
  return [...buckets.values()];
}

/**
 * Tarjan's algorithm with an explicit work stack.
 *
 * The recursive form is shorter, but its depth is the length of the longest
 * path through the win graph, and a leaderboard with tens of thousands of
 * entries built from a mostly transitive tournament reaches that depth. A
 * stack overflow in the guard that is supposed to catch bad fits is the worst
 * possible place for one.
 */
function stronglyConnectedComponents(n: number, adjacency: readonly (readonly number[])[]): number[][] {
  const discovered: number[] = new Array<number>(n).fill(-1);
  const low: number[] = new Array<number>(n).fill(0);
  const onStack: boolean[] = new Array<boolean>(n).fill(false);
  const chain: number[] = [];
  const components: number[][] = [];
  const frames: { v: number; edge: number }[] = [];
  let counter = 0;

  for (let start = 0; start < n; start++) {
    if (discovered[start] !== -1) continue;
    frames.push({ v: start, edge: 0 });
    discovered[start] = counter;
    low[start] = counter;
    counter++;
    chain.push(start);
    onStack[start] = true;

    while (frames.length > 0) {
      const frame = frames[frames.length - 1]!;
      const v = frame.v;
      const neighbours = adjacency[v]!;
      let descended = false;
      while (frame.edge < neighbours.length) {
        const w = neighbours[frame.edge]!;
        frame.edge++;
        if (discovered[w] === -1) {
          discovered[w] = counter;
          low[w] = counter;
          counter++;
          chain.push(w);
          onStack[w] = true;
          frames.push({ v: w, edge: 0 });
          descended = true;
          break;
        }
        if (onStack[w] && discovered[w]! < low[v]!) low[v] = discovered[w]!;
      }
      if (descended) continue;

      if (low[v] === discovered[v]) {
        const component: number[] = [];
        for (;;) {
          const w = chain.pop()!;
          onStack[w] = false;
          component.push(w);
          if (w === v) break;
        }
        components.push(component);
      }
      frames.pop();
      const parent = frames[frames.length - 1];
      if (parent !== undefined && low[v]! < low[parent.v]!) low[parent.v] = low[v]!;
    }
  }
  return components;
}

export interface Condensation {
  /** Item indexes per component, in dominance order. */
  readonly groups: readonly (readonly number[])[];
  /** Component index for each item. */
  readonly membership: readonly number[];
}

/**
 * Smallest-first priority queue over component anchors.
 *
 * Kahn's algorithm with a plain array and a re-sort per step is quadratic in
 * the number of components, and a tournament where nothing beat anything has
 * one component per item. The gate is supposed to be cheap enough to run on
 * every ingest, so it cannot degrade to quadratic on exactly the input it is
 * most likely to reject.
 */
class MinHeap {
  private readonly values: number[] = [];

  constructor(private readonly key: readonly number[]) {}

  get size(): number {
    return this.values.length;
  }

  push(value: number): void {
    const heap = this.values;
    heap.push(value);
    let at = heap.length - 1;
    while (at > 0) {
      const parent = (at - 1) >> 1;
      if (this.key[heap[parent]!]! <= this.key[heap[at]!]!) break;
      const swap = heap[parent]!;
      heap[parent] = heap[at]!;
      heap[at] = swap;
      at = parent;
    }
  }

  pop(): number {
    const heap = this.values;
    const top = heap[0]!;
    const last = heap.pop()!;
    if (heap.length === 0) return top;
    heap[0] = last;
    let at = 0;
    for (;;) {
      const left = 2 * at + 1;
      const right = left + 1;
      let best = at;
      if (left < heap.length && this.key[heap[left]!]! < this.key[heap[best]!]!) best = left;
      if (right < heap.length && this.key[heap[right]!]! < this.key[heap[best]!]!) best = right;
      if (best === at) break;
      const swap = heap[best]!;
      heap[best] = heap[at]!;
      heap[at] = swap;
      at = best;
    }
    return top;
  }
}

/**
 * Strong components ordered so that a dominating component always comes before
 * the components it beats, with a deterministic tie break between components
 * that never met. Tarjan alone would leave that order dependent on which item
 * happened to appear first in the input.
 */
function condense(n: number, adjacency: readonly (readonly number[])[]): Condensation {
  const raw = stronglyConnectedComponents(n, adjacency);
  const rawMembership: number[] = new Array<number>(n).fill(-1);
  for (let c = 0; c < raw.length; c++) for (const v of raw[c]!) rawMembership[v] = c;

  const m = raw.length;
  const edges: Set<number>[] = Array.from({ length: m }, () => new Set<number>());
  const indegree: number[] = new Array<number>(m).fill(0);
  for (let v = 0; v < n; v++) {
    for (const w of adjacency[v]!) {
      const cv = rawMembership[v]!;
      const cw = rawMembership[w]!;
      if (cv !== cw && !edges[cv]!.has(cw)) {
        edges[cv]!.add(cw);
        indegree[cw] = indegree[cw]! + 1;
      }
    }
  }

  // Smallest member index, used only to break ties between components that
  // never met, so that two runs over the same input agree on the output order.
  const anchor = raw.map((component) => component.reduce((best, v) => (v < best ? v : best), n));
  const ready = new MinHeap(anchor);
  for (let c = 0; c < m; c++) if (indegree[c] === 0) ready.push(c);
  const order: number[] = [];
  while (ready.size > 0) {
    const c = ready.pop();
    order.push(c);
    for (const d of edges[c]!) {
      indegree[d] = indegree[d]! - 1;
      if (indegree[d] === 0) ready.push(d);
    }
  }

  const groups = order.map((c) => [...raw[c]!].sort((x, y) => x - y));
  const membership: number[] = new Array<number>(n).fill(-1);
  for (let c = 0; c < groups.length; c++) for (const v of groups[c]!) membership[v] = c;

  return { groups, membership };
}

/**
 * Build the win digraph and read the existence of the estimate off it.
 *
 * The edge rule is the load bearing part. An item points at everyone it beat,
 * and a modelled tie points both ways, because a tie term in the likelihood is
 * maximised when the two strengths are equal and so pushes back against either
 * one running away. Ford's condition then says the estimate exists exactly when
 * this digraph is strongly connected.
 */
export function analyze(dataset: Dataset): GraphReport {
  const n = dataset.items.length;
  const adjacency: number[][] = Array.from({ length: n }, () => []);
  for (const cell of dataset.pairs) {
    if (cell.wins > 0 || cell.ties > 0) adjacency[cell.i]!.push(cell.j);
    if (cell.losses > 0 || cell.ties > 0) adjacency[cell.j]!.push(cell.i);
  }

  const weak = weakComponents(n, dataset.pairs);
  const condensation = condense(n, adjacency);
  const names = (indexes: readonly number[]): string[] => indexes.map((k) => dataset.items[k]!);

  const strongComponents = condensation.groups.map(names);
  const weakComponentNames = weak.map((group) => names([...group].sort((x, y) => x - y)));

  const base: Omit<GraphReport, 'estimateExists' | 'separation'> = {
    items: dataset.items,
    comparisonCount: dataset.comparisonCount,
    decisiveCount: dataset.decisiveCount,
    tieCount: dataset.observedTieCount,
    discardedTieCount: dataset.discardedTieCount,
    weakComponents: weakComponentNames,
    strongComponents,
  };

  if (condensation.groups.length === 1) {
    return { ...base, estimateExists: true, separation: null };
  }

  const dropNote =
    dataset.tiePolicy === 'drop' && dataset.discardedTieCount > 0
      ? ` Note that ties: "drop" removed ${dataset.discardedTieCount} tie ${plural(dataset.discardedTieCount, 'result', 'results')} before this check ran, so a pair whose only meeting was a tie counts here as never compared.`
      : '';

  if (weakComponentNames.length > 1) {
    const shown = weakComponentNames.slice(0, MAX_GROUPS_IN_MESSAGE);
    const groupsText =
      shown.map((group, k) => `group ${k + 1} (${formatItems(group)})`).join(', ') +
      (weakComponentNames.length > shown.length
        ? `, and ${weakComponentNames.length - shown.length} further ${plural(weakComponentNames.length - shown.length, 'group', 'groups')}`
        : '');
    const explanation =
      `The comparison graph is not connected, so the maximum likelihood estimate does not exist and no single ranking covers all ${n} items. ` +
      `The items fall into ${weakComponentNames.length} groups that were never compared against each other in either direction: ${groupsText}. ` +
      'No amount of evidence inside one group says anything about how it ranks against another group, so a fit that returns one leaderboard is reporting a cross group ordering produced by the starting values and the stopping rule rather than by the data. ' +
      'Add at least one comparison linking the groups, or pass onSeparation: "partition" to fit each group on its own and receive rank intervals that mark cross group pairs as undetermined.' +
      dropNote;
    const report: SeparationReport = {
      kind: 'disconnected',
      undefeated: [],
      winless: [],
      witness: null,
      groups: weakComponentNames,
      explanation,
    };
    return { ...base, estimateExists: false, separation: report };
  }

  const undefeated: string[] = [];
  const winless: string[] = [];
  for (let k = 0; k < n; k++) {
    const w = dataset.effectiveWins[k]!;
    const l = dataset.effectiveLosses[k]!;
    const t = dataset.effectiveTies[k]!;
    if (w + l + t === 0) continue;
    if (l === 0 && t === 0) undefeated.push(dataset.items[k]!);
    if (w === 0 && t === 0) winless.push(dataset.items[k]!);
  }

  const above = condensation.groups[0]!;
  const aboveSet = new Set(above);
  const below: number[] = [];
  for (let k = 0; k < n; k++) if (!aboveSet.has(k)) below.push(k);
  let crossing = 0;
  for (const cell of dataset.pairs) {
    const iIn = aboveSet.has(cell.i);
    const jIn = aboveSet.has(cell.j);
    if (iIn !== jIn) crossing += cell.total;
  }

  const kind: SeparationKind = undefeated.length > 0 || winless.length > 0 ? 'complete' : 'quasi-complete';
  const aboveNames = names(above);
  const belowNames = names(below);

  const headline =
    kind === 'complete'
      ? [
          undefeated.length > 0
            ? `${formatItems(undefeated)} never lost and never tied`
            : null,
          winless.length > 0 ? `${formatItems(winless)} never won and never tied` : null,
        ]
          .filter((part): part is string => part !== null)
          .join(', and ')
      : `the ${above.length} ${plural(above.length, 'item', 'items')} ${formatItems(aboveNames)} won all ${crossing} ${plural(crossing, 'comparison', 'comparisons')} against the remaining ${below.length} and never lost or tied to any of them`;

  const explanation =
    `${kind === 'complete' ? 'Complete separation' : 'Quasi complete separation'}: ${headline}, so the likelihood keeps increasing as those strengths move apart and the maximum likelihood estimate does not exist. ` +
    'This does not surface as a failure to converge. An MM or gradient loop keeps climbing, slows down as it climbs, hits the iteration cap and returns a large finite strength that renders in a leaderboard as a measurement, with a confidence interval drawn around a point that is not a maximum. ' +
    `The witnessing split is (${formatItems(aboveNames)}) above (${formatItems(belowNames)}), with all ${crossing} ${plural(crossing, 'comparison', 'comparisons')} across it won by the first group. ` +
    'Add a result that crosses the split the other way, apply a penalty such as adding a fraction of a win and a fraction of a loss to every observed pair, or pass onSeparation: "partition" to receive the part of the ordering the data do determine.' +
    dropNote;

  const report: SeparationReport = {
    kind,
    undefeated,
    winless,
    witness: { above: aboveNames, below: belowNames },
    groups: strongComponents,
    explanation,
  };
  return { ...base, estimateExists: false, separation: report };
}

function winDigraph(dataset: Dataset): number[][] {
  const adjacency: number[][] = Array.from({ length: dataset.items.length }, () => []);
  for (const cell of dataset.pairs) {
    if (cell.wins > 0 || cell.ties > 0) adjacency[cell.i]!.push(cell.j);
    if (cell.losses > 0 || cell.ties > 0) adjacency[cell.j]!.push(cell.i);
  }
  return adjacency;
}

/** Component structure for the fitter, recomputed from the same edge rule. */
export function condensationOf(dataset: Dataset): Condensation {
  return condense(dataset.items.length, winDigraph(dataset));
}

/**
 * Transitive closure of the condensation: reaches[a][b] means every item in
 * component a is known to be stronger than every item in component b.
 *
 * Held separately from the condensation because it costs a square in the
 * number of components, and `analyzeComparisons` is meant to be cheap enough
 * to run as an ingest gate on a dataset with thousands of unbeaten items.
 */
export function componentReachability(dataset: Dataset, condensation: Condensation): boolean[][] {
  const m = condensation.groups.length;
  const adjacency = winDigraph(dataset);
  const reaches: boolean[][] = Array.from({ length: m }, () => new Array<boolean>(m).fill(false));
  const direct: Set<number>[] = Array.from({ length: m }, () => new Set<number>());
  for (let v = 0; v < adjacency.length; v++) {
    const cv = condensation.membership[v]!;
    for (const w of adjacency[v]!) {
      const cw = condensation.membership[w]!;
      if (cv !== cw) direct[cv]!.add(cw);
    }
  }
  // Components are already in dominance order, so every successor of k sits at
  // a later index and its row is final before this one is read.
  for (let k = m - 1; k >= 0; k--) {
    for (const d of direct[k]!) {
      reaches[k]![d] = true;
      const row = reaches[d]!;
      for (let t = 0; t < m; t++) if (row[t]) reaches[k]![t] = true;
    }
  }
  return reaches;
}

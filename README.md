# pairwise-strength-fit

Turn head to head results into ranked strengths, and refuse when the data do not contain a ranking.

Bradley-Terry and Davidson maximum likelihood, ties modelled rather than discarded, connectivity and separation checked before anything is estimated, and confidence intervals on the ranks as well as on the strengths. No runtime dependencies.

```ts
import { fit, winProbability } from 'pairwise-strength-fit';

const result = fit([
  { a: 'alpha', b: 'beta',  outcome: 'a',   count: 7 },
  { a: 'alpha', b: 'beta',  outcome: 'b',   count: 3 },
  { a: 'beta',  b: 'gamma', outcome: 'a',   count: 6 },
  { a: 'beta',  b: 'gamma', outcome: 'tie', count: 4 },
  { a: 'alpha', b: 'gamma', outcome: 'a',   count: 8 },
  { a: 'alpha', b: 'gamma', outcome: 'b',   count: 2 },
]);

for (const item of result.items) {
  console.log(item.rank, item.item, item.strength.toFixed(3), item.rankInterval);
}
// 1 alpha   0.949  [ 1, 2 ]
// 2 beta    0.195  [ 1, 3 ]
// 3 gamma  -1.144  [ 2, 3 ]

result.tieParameter;                        // 0.391
winProbability(result, 'alpha', 'gamma');   // { a: 0.793, b: 0.098, tie: 0.109 }
```

Nothing in that leaderboard is settled. Sixty games across three items put alpha somewhere in the top two and beta anywhere at all.

## The loop that fits this is thirty lines, and it lies

Hunter's MM iteration for Bradley-Terry is short enough to write from memory. Count wins, divide, normalise, repeat until the numbers stop moving. `test/naive.ts` is that implementation in full, including the ties as half wins and the geometric mean normalisation, and it is used side by side with this package throughout `test/separation.test.ts`.

Now give it a tournament where one item never loses:

```
alpha beat beta   5 times
alpha beat gamma  5 times
beta and gamma    3 wins each
```

The maximum likelihood estimate does not exist. The likelihood rises for as long as alpha's strength rises, so there is no maximiser to find, only a direction to walk in. What the loop does about that:

```ts
naiveBradleyTerry(data, { tolerance: 1e-3 }).strengthOf('alpha');  // 4.99, converged after 666 steps
naiveBradleyTerry(data, { tolerance: 1e-5 }).strengthOf('alpha');  // 8.06, converged after 66666 steps
```

Both runs report success. Both return a plausible finite number. They disagree by three log units, and neither number is a property of the tournament: the parameter is walking off to infinity roughly like the logarithm of the iteration count, so the per step movement decays like one over the iteration count, and **any** stopping rule written on how far the parameters moved is eventually satisfied. Tighten the tolerance and the answer grows. Raise the iteration cap and the answer grows. The confidence interval that gets drawn around it is centred on a point that is not a maximum, and the leaderboard prints alpha at 4.99 as though someone measured it.

## The disconnected case is worse, because the fit is genuinely converged

Two clusters that never played each other:

```
alpha beat beta   5 times, beta beat alpha   3 times
gamma beat delta  9 times, delta beat gamma  1 time
```

```ts
const naive = naiveBradleyTerry(data, { tolerance: 1e-12 });
naive.converged;                    // true, after one iteration
naive.movement;                     // 2.8e-16
naive.strengthOf('gamma') > naive.strengthOf('alpha');   // true
```

This is not a slow climb that got cut off. It is a real maximum of the likelihood, reached exactly, with a gradient of zero. It is just not a unique one: adding a constant to alpha and beta together and subtracting it from gamma and delta changes nothing about the likelihood. The geometric mean normalisation picks one of those infinitely many equally good answers, and that arbitrary choice comes out as a claim that gamma outranks alpha. Gamma and alpha have never met.

So the gradient check that would eventually catch the separated case cannot catch this one. **No convergence criterion can.** The problem is not in the optimiser, it is in the shape of the comparison graph, and it has to be diagnosed there.

## What this package checks instead

Build a directed graph where item i points at item j if i beat j at least once. Ford's condition, from 1957, says the Bradley-Terry estimate exists and is unique exactly when that digraph is strongly connected. The proof is the same argument the two examples above make concretely: if the items can be split into a set A and a set B with no edge from B back into A, then raising every strength in A raises the likelihood forever.

Strong connectivity subsumes both failures. Two clusters that never met are not strongly connected because there are no edges between them at all. An undefeated item is not strongly connected to the rest because nothing points back at it. So one Tarjan pass over the win digraph answers the whole question, and `analyzeComparisons` runs it without fitting anything:

```ts
const report = analyzeComparisons(data);
report.estimateExists;        // false
report.separation.kind;       // 'disconnected' | 'complete' | 'quasi-complete'
report.strongComponents;      // the parts that do have an internal ranking, strongest first
```

The three kinds are worth distinguishing because the fix is different for each. `complete` names an item that never lost or never won, and one result in the other direction repairs it. `quasi-complete` has no such item: it is a group of items that collectively beat everything outside the group, which is easy to miss by eye and which no per item win rate reveals. `disconnected` cannot be repaired by any amount of extra data inside the existing groups, only by a comparison that links them.

`fit` throws `SeparationError` on all three by default. The message names the items, gives the witnessing split, and says what to do about it.

## A tie points both ways, and the tie policy runs before the check

A tie is an edge in both directions. That is not a scoring convention, it is what the likelihood says: the Davidson tie term is maximised when the two strengths are equal, so a tie actively resists either item running away, exactly the way one win each way would. An undefeated item that once drew is no longer undefeated, and the estimate exists.

Which means the tie policy has to be applied before the connectivity check rather than after, and this package applies it in one place, when the comparisons are first tabulated:

```ts
analyzeComparisons(data).estimateExists;                    // true
analyzeComparisons(data, { ties: 'drop' }).estimateExists;  // false
```

Under `ties: 'drop'` a pair whose only meeting was a tie is a pair that never met, so the graph is a different graph. An implementation that checks connectivity on the raw comparison list and then drops ties inside the fitter passes its own check and separates anyway. The error message says so out loud when it applies: `ties: "drop" removed 5 tie results before this check ran`.

## The tie parameter has a boundary of its own

The Davidson model adds one parameter for how likely ties are. It has its own way of not existing, and it is not a connectivity problem, so the graph check will not see it.

If every comparison is a tie, the model can always fit the data better by claiming ties are more likely still, and the tie parameter runs to infinity while the strengths sit happily at zero. The derivative of the log likelihood with respect to the tie parameter tends to `(ties - comparisons) / nu` as the parameter grows, so it turns negative if and only if at least one result was decisive. That is the exact condition, and `fit` tests it directly rather than watching the loop:

```ts
fit(allTies);
// TieParameterError: Every one of the 12 comparisons is a tie ... The strengths
// themselves are fine and all equal, it is the tie parameter that is unbounded.
// Supply at least one decisive result, or pass ties: "split" ...
```

The mirror case is benign and is handled rather than refused. With no ties in the data the tie parameter is zero, which is on the edge of the parameter space, so the model degenerates to plain Bradley-Terry. The fit proceeds, the parameter is dropped from the information matrix (a standard error at a boundary means nothing), and `tieParameterAtBoundary` says what happened.

## Convergence is tested on the derivative

Given all of the above, the stopping rule is on the score equations rather than on parameter movement:

```
residual = max over parameters of |observed score minus expected score| / comparison count
```

At a maximum that is zero. On a run climbing towards infinity it is not, no matter how slow the climb has become. Running out of iterations throws `ConvergenceError` carrying the residual it reached, rather than returning the last iterate.

The iteration itself is MM with a Newton polish, both under one backtracking line search. MM is safe and never diverges, but its convergence is linear and the rate degrades precisely as a dataset approaches separation, which is the neighbourhood this package lives in. A tournament with one item at ten wins and one loss is perfectly well identified and takes tens of thousands of MM steps to settle, against five with the polish.

One detail there is easy to get wrong. The obvious line search accepts a step only if the log likelihood strictly increases. Near the maximum a Newton step gains an amount quadratic in the gradient, so once the gradient reaches the square root of machine epsilon the gain drops below the last bit of the log likelihood and every subsequent step is rejected. That puts a floor of about 1e-8 on the achievable gradient for no reason other than how the test was written. The acceptance here tolerates a decrease of a few units in the last place, which is small enough to be rounding and large enough to let the polish finish.

## Standard errors need to know which differences exist

The information matrix is singular by construction, because shifting every strength by the same constant changes nothing. The usual fix is to drop a reference item, or to add the all ones vector to the null space and take a pseudo-inverse. Both are correct for a connected dataset and both are wrong the moment the data are partitioned.

With `onSeparation: 'partition'`, `fit` keeps going on a dataset with no overall estimate. It drops the comparisons that cross between components (in the limit that defines the separated fit those are predicted with probability one and contribute nothing, so what remains is exactly the limit of the profile likelihood), fits the blocks that are left, and reports the between component ordering from the graph instead of from a number. Every component now has its own free constant, so the null space is one indicator vector per component, not one vector overall. A solver handed only the all ones vector returns small, finite, confident standard errors for differences between items that share no origin at all.

So the null space is constructed from the component membership, the pseudo-inverse is taken against that basis, and every difference across a component boundary comes back as `null`:

```ts
const result = fit(twoClusters, { onSeparation: 'partition' });
result.stdErrorOfDifference('alpha', 'beta');    // 0.73
result.stdErrorOfDifference('alpha', 'gamma');   // null
winProbability(result, 'alpha', 'gamma');        // throws NotComparableError
```

The same basis is used for the Newton direction during fitting, for the same reason: the step has to live in the subspace the parameters are identified in.

## Rank intervals separate uncertainty from ignorance

`rank` is a position in the returned sort order and nothing more. `rankInterval` is the claim: the best and the worst rank not ruled out. Two different things widen it.

Inside a component the order of two items is uncertain when their difference is not significant at the requested level. That is ordinary statistics, and `rankAdjustment: 'bonferroni'` spreads the level across all pairwise order tests if you want the family wise version.

Across components the order is not uncertain, it is undefined. If neither component dominates the other in the win digraph, nothing in the data orders them, and the interval widens to cover every position they could occupy. For the two clusters above:

```
alpha  [1, 4]     gamma  [1, 3]
beta   [1, 4]     delta  [2, 4]
```

Gamma beat delta nine times out of ten, so that one pair is settled and both of their intervals reflect it. Nothing else is: gamma might be first overall or third, because it has never played alpha or beta. Compare that with the naive fit, which prints gamma above alpha with no interval at all.

`incomparableComponents` lists which groups are affected, so the two reasons never get confused with each other.

## Judge verdicts in, leaderboard out

The data an eval actually produces is not a list of `{ a, b, outcome }`. It is a JSONL file of judge verdicts, one per line, with a `winner` field that holds an item name, or `a`, or `model_b`, or `tie`, or whatever the judge prompt asked for. `parseVerdicts` reads that file, and `comparisonsFromVerdicts` reads the same records once parsed:

```ts
import { fit, parseVerdicts, toElo } from 'pairwise-strength-fit';

const { comparisons, skipped } = parseVerdicts(readFileSync('verdicts.jsonl', 'utf8'), { onInvalid: 'skip' });
const ratings = toElo(fit(comparisons));
// prompt-v2  1164.9  [1026.1, 1303.6]
// prompt-v1  1033.9  [ 910.3, 1157.4]
// prompt-v3   801.3  [ 653.3,  949.3]
```

The winner is matched against the two item names exactly, and against three lists of labels after trimming and lower casing: `a`, `model_a`, `left`, `1` for the first slot, the mirror set for the second, and `tie`, `draw`, `both`, `neither`, `tie (bothbad)` or a JSON null for nobody. `aField`, `bField` and `winnerField` rename the fields, so arena style records with `model_a` and `model_b` need two options and no preprocessing. A positive integer `count` on a record is carried through as the multiplicity.

A judge that answers in free text produces verdicts that match nothing. By default the first one throws `InvalidComparisonError` carrying its line number. With `onInvalid: 'skip'` they are set aside and every one is listed in `skipped` with its line and the reason, so the number of results the ranking rests on is never quietly smaller than the number of lines in the file.

One case is refused under either policy. A record such as `{ a: 'b', b: 'x', winner: 'b' }` has two readings, the item named `b` and the second slot, and they are opposite results. A precedence rule would pick one silently and flip the other, so this throws and asks for label lists that do not collide with the item names.

`toElo` is a change of units and nothing more: `1000 + 400 * log10` of the strength ratio, so 400 points is ten to one odds among decisive results. The intervals are the fit's own intervals rescaled. `anchor: { item, rating }` pins a reference item the way public leaderboards do, and then each standard error is that of the difference to the anchor, which is the quantity an anchored rating actually states. Items in a component the anchor is not connected to come back with a `null` rating rather than a number measured from an unrelated origin.

The same pipeline runs from a shell, which is the form a CI job wants:

```bash
npx pairwise-strength-fit verdicts.jsonl --skip-invalid > leaderboard.json
cat verdicts.jsonl | npx pairwise-strength-fit --anchor baseline=1000
```

It exits 0 with a leaderboard, 1 on a usage or read problem, and 2 when the data were refused, with the reason on standard output as JSON, including the separation report. A job that gates on the ranking therefore fails on a dataset that does not contain one, instead of publishing a number. `--help` lists the options.

## Known limitations

**The Davidson extension of Ford's condition is not the classical theorem.** Ford proved existence and uniqueness for Bradley-Terry, where the edges are wins. Treating a modelled tie as an edge in both directions is justified by the tie term being strictly maximised at equal strengths, and it agrees with the `split` policy, which reduces to Bradley-Terry exactly. It is not a citation.

**Rank intervals are built from pairwise normal approximation tests, not from a simultaneous confidence region.** With `rankAdjustment: 'none'` the coverage statement is per pair. Bonferroni over all pairs is conservative. Neither is the exact simultaneous interval, and for very small counts the normal approximation to the log strength difference is the weaker link anyway. A bootstrap would be better and is not implemented.

**Rank intervals cost a square in the number of items**, because every pair is tested. `analyzeComparisons` is linear and is the thing to reach for as an ingest gate on a large catalogue.

**The Newton polish is switched off above 300 parameters**, where a dense cubic solve stops paying for itself. Above that the fit is MM only, and a large dataset that is close to separated may need `maxIterations` raised or `tolerance` relaxed. The refusal is unaffected: the connectivity check does not care how many items there are, and it walks the graph iteratively so a chain of twenty thousand items does not touch the call stack.

**The observed information is computed by central differences of the analytic gradient**, not from a second closed form. The gradient is exact, so this costs a digit or two in the standard errors and nothing in the point estimates.

**Standard errors are asymptotic.** They come from the curvature at the maximum and mean what they usually mean: not much when an item has played four games.

**A partitioned fit estimates the tie parameter from within component comparisons only.** Comparisons that cross a component boundary are never ties, since a tie would have merged the two components, so nothing is lost there. But the parameter is shared across all the blocks that remain, which is an assumption rather than a finding.

**The Elo scale inherits the Davidson caveat.** With ties modelled, a rating gap gives the odds between the two decisive outcomes, not an expected score with ties counted as half. Pass `ties: 'split'` if the ratings have to mean what a chess rating means.

**Item names are compared exactly.** No trimming, no case folding, no unicode normalisation. `Alpha` and `alpha` are two items, and two items that never met are a disconnected graph, which this will tell you about rather than quietly merging them.

## Test

```bash
npm install
npm test   # 155 tests: separation, disconnection, ties, intervals, refusals, verdicts, Elo, CLI
```

`test/separation.test.ts` runs the naive implementation in `test/naive.ts` against the same inputs as the real one, so the failure being described is executed rather than asserted.

## License

MIT

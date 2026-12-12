/**
 * Rules from a tree ensemble in the manner of inTrees (Deng 2019, "Interpreting tree ensembles with inTrees"):
 *
 * 1. extract the condition of every node down to a depth from every tree (omai `nodeRegions`, read as omai literals);
 * 2. measure each condition on the rows: the rows it covers (omai `coverageOf`), the majority class of a target among
 *    them, and the error, the share of covered rows of another class;
 * 3. prune each condition by leave-one-out: try dropping each literal, last first, and drop it when the relative rise of
 *    the error, (E₋ᵢ − E₀) / max(E₀, 10⁻⁶), is below a decay threshold (inTrees' default 0.05);
 * 4. summarise the distinct pruned conditions into an ordered list (inTrees' simplified tree ensemble learner, STEL):
 *    repeatedly append the rule with the smallest error on the rows not yet covered, ties to the larger cover and then
 *    the shorter rule, remove the rows it covers, and stop when the default rule (the majority class of the rows left)
 *    is at least as good. A rule must cover at least `minCoverage` of all rows among the rows left (0 keeps inTrees'
 *    behaviour, a larger value gives shorter lists).
 *
 * The target is the ensemble's own prediction on the rows when the list should imitate the ensemble (an explanation),
 * or the labels when it should predict them (inTrees' default). The list is an omai `RuleModel` of kind `list`, so
 * omai `predictCounts` applies it.
 *
 * Stands in for a missing engine function (OMAI_ENGINE_GAPS.md, explanation-by-rules-1): `explain.ensembleRuleList`.
 */
import { coverageOf, type Literal, type RuleModel } from 'omai-engine/rules'
import { type FittedTree, nodeRegions } from 'omai-engine/trees'

/** A condition measured on rows: the rows it covers, its majority class and its error. */
export type MeasuredCondition = { literals: Literal[]; covered: number; label: number; error: number }

/** Row-major rows and their number of columns. */
export type FlatRows = { data: Float64Array; d: number }

/**
 * The condition of every non-root node at depth at most `maxDepth` of every tree, as omai literals: a finite lower
 * end of the node's region is `>`, a finite upper end `<=`, feature by feature.
 */
export function harvestConditions(trees: readonly FittedTree[], maxDepth: number): Literal[][] {
  const out: Literal[][] = []
  for (const tree of trees) {
    const regions = nodeRegions(tree)
    const depth = new Array<number>(tree.left.length).fill(0)
    for (let i = 0; i < tree.left.length; i++) {
      if (tree.left[i] >= 0) {
        depth[tree.left[i]] = depth[i] + 1
        depth[tree.right[i]] = depth[i] + 1
      }
    }
    for (let i = 1; i < tree.left.length; i++) {
      const r = regions[i]
      if (r === undefined || depth[i] > maxDepth) continue
      const literals: Literal[] = []
      r.lower.forEach((v, j) => {
        if (Number.isFinite(v)) literals.push({ feature: j, op: '>', value: v })
      })
      r.upper.forEach((v, j) => {
        if (Number.isFinite(v)) literals.push({ feature: j, op: '<=', value: v })
      })
      out.push(literals)
    }
  }
  return out
}

/**
 * The rows a condition covers among the active rows (all rows when `active` is left out), the majority class of the
 * target among them (ties to the smaller class) and the share of them of another class (1 when it covers none).
 */
export function measureCondition(
  literals: readonly Literal[],
  rows: FlatRows,
  target: ArrayLike<number>,
  classes: readonly number[],
  active?: Uint8Array,
): MeasuredCondition {
  const mask = coverageOf(literals, rows.data, rows.d)
  const counts = new Array<number>(classes.length).fill(0)
  let covered = 0
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i] || (active && !active[i])) continue
    covered++
    counts[classes.indexOf(target[i])]++
  }
  let best = 0
  for (let c = 1; c < counts.length; c++) if (counts[c] > counts[best]) best = c
  return {
    literals: [...literals],
    covered,
    label: classes[best],
    error: covered === 0 ? 1 : 1 - counts[best] / covered,
  }
}

/** inTrees' leave-one-out pruning of one condition with the relative decay threshold (see the module comment). */
export function pruneCondition(
  literals: readonly Literal[],
  rows: FlatRows,
  target: ArrayLike<number>,
  classes: readonly number[],
  decay: number,
): Literal[] {
  let current = [...literals]
  let e0 = measureCondition(current, rows, target, classes).error
  for (let k = current.length - 1; k >= 0 && current.length > 1; k--) {
    const without = current.filter((_, j) => j !== k)
    const e = measureCondition(without, rows, target, classes).error
    if ((e - e0) / Math.max(e0, 1e-6) < decay) {
      current = without
      e0 = e
    }
  }
  return current
}

/** A key of a condition independent of the order of its literals. */
export function conditionKey(literals: readonly Literal[]): string {
  return literals
    .map((l) => `${l.feature}${l.op}${l.value}`)
    .sort()
    .join('&')
}

/** A rule of the summarised list with what it captures: the rows it is the first to cover, and its error on them. */
export type ListedRule = { literals: Literal[]; label: number; captured: number; error: number }

/** An ordered rule list from inTrees' summariser, as an omai `RuleModel` and with each rule's capture. */
export type EnsembleRuleList = { model: RuleModel; rules: ListedRule[]; defaultLabel: number }

/** inTrees' simplified tree ensemble learner over measured conditions (see the module comment). */
export function summariseConditions(
  pool: readonly MeasuredCondition[],
  rows: FlatRows,
  target: ArrayLike<number>,
  classes: readonly number[],
  options: { minCoverage?: number; maxRules?: number } = {},
): EnsembleRuleList {
  const n = target.length
  const minRows = Math.max(1, Math.ceil((options.minCoverage ?? 0) * n - 1e-9))
  const maxRules = options.maxRules ?? 100
  const masks = pool.map((c) => coverageOf(c.literals, rows.data, rows.d))
  const active = new Uint8Array(n).fill(1)
  let left = n
  const countsOf = (mask: Uint8Array | null) => {
    const counts = new Array<number>(classes.length).fill(0)
    for (let i = 0; i < n; i++) if (active[i] && (mask === null || mask[i])) counts[classes.indexOf(target[i])]++
    return counts
  }
  const rules: ListedRule[] = []
  const modelRules: RuleModel['rules'] = []
  let defaultCounts = countsOf(null)
  while (left > 0 && rules.length < maxRules) {
    defaultCounts = countsOf(null)
    const dBest = defaultCounts.indexOf(Math.max(...defaultCounts))
    const defaultError = 1 - defaultCounts[dBest] / left
    let pick = -1
    let pickCovered = 0
    let pickError = Infinity
    let pickLabel = 0
    pool.forEach((c, k) => {
      const counts = countsOf(masks[k])
      const covered = counts.reduce((a, b) => a + b, 0)
      if (covered < minRows) return
      const label = counts.indexOf(Math.max(...counts))
      const error = 1 - counts[label] / covered
      const better =
        error < pickError - 1e-12 ||
        (Math.abs(error - pickError) <= 1e-12 &&
          (covered > pickCovered || (covered === pickCovered && c.literals.length < pool[pick].literals.length)))
      if (better) {
        pick = k
        pickCovered = covered
        pickError = error
        pickLabel = label
      }
    })
    // The default rule covers every row left, so it wins any tie in error.
    if (pick < 0 || defaultError <= pickError + 1e-12) break
    const counts = countsOf(masks[pick])
    rules.push({
      literals: pool[pick].literals,
      label: classes[pickLabel],
      captured: pickCovered / n,
      error: pickError,
    })
    modelRules.push({ literals: pool[pick].literals, label: pickLabel, counts })
    for (let i = 0; i < n; i++) {
      if (active[i] && masks[pick][i]) {
        active[i] = 0
        left--
      }
    }
  }
  if (left === 0) {
    // No row is left: the default takes the majority class of all rows (inTrees).
    const all = new Array<number>(classes.length).fill(0)
    for (let i = 0; i < n; i++) all[classes.indexOf(target[i])]++
    defaultCounts = all
  } else defaultCounts = countsOf(null)
  const defaultIndex = defaultCounts.indexOf(Math.max(...defaultCounts))
  return {
    model: { kind: 'list', classes: [...classes], nFeatures: rows.d, rules: modelRules, defaultCounts },
    rules,
    defaultLabel: classes[defaultIndex],
  }
}

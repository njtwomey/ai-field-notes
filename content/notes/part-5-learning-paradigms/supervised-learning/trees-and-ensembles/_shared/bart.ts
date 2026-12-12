/**
 * Bayesian additive regression trees (Chipman, George and McCulloch 2010) by backfitting Markov chain Monte Carlo,
 * composed on omai as a stand-in for a missing engine method (see OMAI_ENGINE_GAPS.md, trees-and-ensembles-3). The
 * pieces are the engine's: candidate split rules (`quantileRules`), the tree-structure prior and its split
 * probabilities (`treePrior`, `logLeaf`, `logSplit`, `defaultMoves`), the χ² quantile that calibrates the noise prior
 * (`chi2`) and keyed normal, gamma and uniform draws. Each sweep updates the m trees one at a time: one
 * Metropolis-Hastings move (grow, prune or change) on the tree's structure given the partial residuals, with the leaf
 * means integrated out, then a draw of its leaf means, then a draw of the noise variance.
 */
import { chi2 } from 'omai-engine/dists'
import { gamma, keyFromPath, normal, uniform } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'
import { defaultMoves, logLeaf, logSplit, quantileRules, treePrior, type TreePrior } from 'omai-engine/trees'

/** A tree over one feature: a leaf with a mean, or a split on rule `rule` (left when x ≤ thresholds[rule]). */
type Leaf = { kind: 'leaf'; mu: number }
type Tree = Leaf | { kind: 'split'; rule: number; left: Tree; right: Tree }

export type BartOptions = {
  /** Number of trees m. */
  trees: number
  /** Sweeps discarded, then sweeps kept. */
  burn: number
  draws: number
  /** Leaf prior scale: sigma_mu = 0.5 / (k sqrt m) on the target rescaled to [-0.5, 0.5]. */
  k: number
  /** Noise prior: sigma² ~ nu lambda / chi²_nu with P(sigma < sd(y)) = q. */
  nu: number
  q: number
  /** Candidate thresholds. */
  rules: number
  seed: number
  /** Called after every sweep with the share of sweeps done. */
  onSweep?: (fraction: number) => void
}

export type BartFit = {
  /** draws[s][g]: the sum of trees at grid point g after kept sweep s, on the original scale of y. */
  draws: number[][]
  /** The noise standard deviation after every sweep (burn-in included), on the original scale. */
  sigma: number[]
  /** Mean number of leaves per tree over the kept sweeps. */
  meanLeaves: number
  /** The share of proposed moves accepted. */
  acceptance: number
}

/** Leaf-specific part of the log marginal likelihood of n residuals summing to s, with mu ~ N(0, tau²) integrated out. */
function leafEvidence(n: number, s: number, sigma2: number, tau2: number): number {
  const v = sigma2 + n * tau2
  return 0.5 * Math.log(sigma2 / v) + (tau2 * s * s) / (2 * sigma2 * v)
}

/**
 * Backfitting MCMC for y = Σ_j g(x; T_j, M_j) + ε, ε ~ N(0, σ²), on one feature, with the default priors of Chipman et
 * al.: split probability 0.95 (1 + depth)^(-2), leaf means N(0, sigma_mu²) and an inverse-χ² noise prior.
 */
export function bart(
  x: readonly number[],
  y: readonly number[],
  grid: readonly number[],
  options: BartOptions,
): BartFit {
  const { trees: m, burn, draws, k, nu, q, seed } = options
  const n = y.length
  const yMin = Math.min(...y)
  const yMax = Math.max(...y)
  const scale = yMax - yMin
  const z = y.map((v) => (v - yMin) / scale - 0.5)
  const ruleSet = quantileRules(
    x.map((v) => [v]),
    options.rules,
  )
  const thresholds = ruleSet.thresholds
  const prior: TreePrior = treePrior({ alpha: 0.95, beta: 2, maxDepth: 8, minLeaf: 1 })
  const tau2 = (0.5 / (k * Math.sqrt(m))) ** 2
  const meanZ = z.reduce((a, v) => a + v, 0) / n
  const sdZ2 = z.reduce((a, v) => a + (v - meanZ) ** 2, 0) / (n - 1)
  // P(sigma < sd) = q  <=>  nu lambda / sd² is the (1 - q) quantile of chi²_nu.
  const lambda = (sdZ2 * item(chi2(nu).ppf(1 - q))) / nu

  // Rules available at a set of rows: those leaving at least one row on each side.
  const available = (rows: readonly number[]) => {
    let lo = Infinity
    let hi = -Infinity
    for (const i of rows) {
      lo = Math.min(lo, x[i])
      hi = Math.max(hi, x[i])
    }
    const out: number[] = []
    thresholds.forEach((t, c) => {
      if (t >= lo && t < hi) out.push(c)
    })
    return out
  }
  // Log prior plus the leaf part of the log evidence; -Infinity when a split leaves a side empty.
  const score = (tree: Tree, r: Float64Array, sigma2: number, rows: number[], depth = 0): number => {
    const avail = available(rows).length
    if (tree.kind === 'leaf') {
      let s = 0
      for (const i of rows) s += r[i]
      return logLeaf(prior, depth, avail) + leafEvidence(rows.length, s, sigma2, tau2)
    }
    const t = thresholds[tree.rule]
    const left = rows.filter((i) => x[i] <= t)
    const right = rows.filter((i) => x[i] > t)
    if (left.length === 0 || right.length === 0) return -Infinity
    return (
      logSplit(prior, depth, avail) +
      score(tree.left, r, sigma2, left, depth + 1) +
      score(tree.right, r, sigma2, right, depth + 1)
    )
  }
  // Nodes of a tree with their rows: leaves, internal nodes, and internal nodes whose children are both leaves.
  type Placed = { node: Tree; rows: number[]; set: (t: Tree) => Tree }
  const places = (tree: Tree, rows: number[]) => {
    const leaves: Placed[] = []
    const internal: Placed[] = []
    const nogs: Placed[] = []
    const walk = (node: Tree, here: number[], set: (t: Tree) => Tree) => {
      if (node.kind === 'leaf') {
        leaves.push({ node, rows: here, set })
        return
      }
      internal.push({ node, rows: here, set })
      if (node.left.kind === 'leaf' && node.right.kind === 'leaf') nogs.push({ node, rows: here, set })
      const t = thresholds[node.rule]
      const { left, right, rule } = node
      walk(
        left,
        here.filter((i) => x[i] <= t),
        (c) => set({ kind: 'split', rule, left: c, right }),
      )
      walk(
        right,
        here.filter((i) => x[i] > t),
        (c) => set({ kind: 'split', rule, left, right: c }),
      )
    }
    walk(tree, rows, (t) => t)
    return { leaves, internal, nogs }
  }

  const all = Array.from({ length: n }, (_, i) => i)
  let forest: Tree[] = Array.from({ length: m }, () => ({ kind: 'leaf', mu: meanZ / m }) as Tree)
  const fit = new Float64Array(n).fill(meanZ)
  const treeFit = forest.map(() => new Float64Array(n).fill(meanZ / m))
  let sigma2 = sdZ2
  const sigma: number[] = []
  const kept: number[][] = []
  let proposed = 0
  let accepted = 0
  let leavesKept = 0
  const r = new Float64Array(n)

  for (let sweep = 0; sweep < burn + draws; sweep++) {
    const u = toFlat(uniform(keyFromPath(seed, sweep, 1), [4 * m]))
    const e = toFlat(normal(keyFromPath(seed, sweep, 2), [64 * m]))
    let ui = 0
    let ei = 0
    for (let j = 0; j < m; j++) {
      // Partial residuals: the target minus every tree but j.
      for (let i = 0; i < n; i++) r[i] = z[i] - fit[i] + treeFit[j][i]
      const tree = forest[j]
      const { leaves, internal, nogs } = places(tree, all)
      const isLeaf = tree.kind === 'leaf'
      const pick = u[ui++]
      const move = isLeaf
        ? 'grow'
        : pick < defaultMoves.grow
          ? 'grow'
          : pick < defaultMoves.grow + defaultMoves.prune
            ? 'prune'
            : 'change'
      const pGrow = isLeaf ? 1 : defaultMoves.grow
      let proposal: Tree | undefined
      let logQ = 0
      if (move === 'grow') {
        const leaf = leaves[Math.min(leaves.length - 1, Math.floor(u[ui++] * leaves.length))]
        const options = available(leaf.rows)
        if (options.length > 0) {
          const rule = options[Math.min(options.length - 1, Math.floor(u[ui++] * options.length))]
          proposal = leaf.set({ kind: 'split', rule, left: { kind: 'leaf', mu: 0 }, right: { kind: 'leaf', mu: 0 } })
          const nogsAfter = places(proposal, all).nogs.length
          logQ = Math.log(defaultMoves.prune / nogsAfter) - Math.log((pGrow / leaves.length) * (1 / options.length))
        }
      } else if (move === 'prune') {
        const nog = nogs[Math.min(nogs.length - 1, Math.floor(u[ui++] * nogs.length))]
        proposal = nog.set({ kind: 'leaf', mu: 0 })
        const leavesAfter = places(proposal, all).leaves.length
        const pGrowAfter = proposal.kind === 'leaf' ? 1 : defaultMoves.grow
        logQ =
          Math.log((pGrowAfter / leavesAfter) * (1 / available(nog.rows).length)) -
          Math.log(defaultMoves.prune / nogs.length)
      } else {
        const node = internal[Math.min(internal.length - 1, Math.floor(u[ui++] * internal.length))]
        const options = available(node.rows)
        const rule = options[Math.min(options.length - 1, Math.floor(u[ui++] * options.length))]
        if (node.node.kind === 'split' && rule !== undefined) {
          proposal = node.set({ ...node.node, rule })
        }
      }
      if (proposal !== undefined) {
        proposed += 1
        const logA = score(proposal, r, sigma2, all) - score(tree, r, sigma2, all) + logQ
        if (Math.log(Math.max(u[ui++], 1e-300)) < logA) {
          forest[j] = proposal
          accepted += 1
        }
      }
      // Leaf means given the structure: normal with precision 1/tau² + n/sigma².
      const current = forest[j]
      const placed = places(current, all).leaves
      const newFit = new Float64Array(n)
      for (const leaf of placed) {
        let s = 0
        for (const i of leaf.rows) s += r[i]
        const precision = 1 / tau2 + leaf.rows.length / sigma2
        const mu = s / sigma2 / precision + e[ei++ % e.length] / Math.sqrt(precision)
        ;(leaf.node as Leaf).mu = mu
        for (const i of leaf.rows) newFit[i] = mu
      }
      for (let i = 0; i < n; i++) fit[i] += newFit[i] - treeFit[j][i]
      treeFit[j] = newFit
    }
    // Noise variance given the fit: inverse gamma with shape (nu + n)/2 and scale (nu lambda + SSE)/2.
    let sse = 0
    for (let i = 0; i < n; i++) sse += (z[i] - fit[i]) ** 2
    const g = item(gamma(keyFromPath(seed, sweep, 3), [1], (nu + n) / 2))
    sigma2 = (nu * lambda + sse) / 2 / g
    sigma.push(Math.sqrt(sigma2) * scale)
    if (sweep >= burn) {
      const curve = grid.map((v) => {
        let total = 0
        for (const tree of forest) {
          let node = tree
          while (node.kind === 'split') node = v <= thresholds[node.rule] ? node.left : node.right
          total += node.mu
        }
        return (total + 0.5) * scale + yMin
      })
      kept.push(curve)
      leavesKept += forest.reduce((a, t) => a + places(t, all).leaves.length, 0) / m
    }
    forest = [...forest]
    options.onSweep?.((sweep + 1) / (burn + draws))
  }
  return {
    draws: kept,
    sigma,
    meanLeaves: leavesKept / Math.max(1, draws),
    acceptance: accepted / Math.max(1, proposed),
  }
}

/** Range of the one feature in the figure. */
export const BART_RANGE: [number, number] = [0, 1]
/** Truth of the figure: a step at 0.4 plus a sine, so trees must add many small pieces. */
export const bartTruth = (x: number) => (x > 0.4 ? 1 : 0) + 0.5 * Math.sin(4 * Math.PI * x)
export const BART_GRID = Array.from({ length: 101 }, (_, i) => i / 100)

export type BartInput = {
  n: number
  noise: number
  trees: number
  burn: number
  draws: number
  k: number
  seed: number
}
export type BartResult = {
  x: number[]
  y: number[]
  mean: number[]
  lower: number[]
  upper: number[]
  /** Up to 20 posterior draws of the curve, evenly spaced along the kept sweeps, for thin lines. */
  samples: number[][]
  sigma: number[]
  meanLeaves: number
  acceptance: number
  /** Mean squared error of the posterior mean against the truth on the grid, and the 90% band's coverage of it. */
  mse: number
  coverage: number
}

/** BART on noisy draws from bartTruth: the posterior mean, a pointwise 90% band and some draws. */
export function bartStudy(input: BartInput, progress: (f: number) => void = () => {}): BartResult {
  const { n, noise, trees, burn, draws, k, seed } = input
  const xs = toFlat(uniform(keyFromPath(seed, 1), [n]))
  const es = toFlat(normal(keyFromPath(seed, 2), [n]))
  const x = Array.from(xs)
  const y = x.map((v, i) => bartTruth(v) + noise * es[i])
  progress(0.05)
  const fit = bart(x, y, BART_GRID, {
    trees,
    burn,
    draws,
    k,
    nu: 3,
    q: 0.9,
    rules: 100,
    seed: 1000 + seed,
    onSweep: (f) => progress(0.05 + 0.9 * f),
  })
  const quantile = (vs: number[], p: number) => {
    const s = [...vs].sort((a, b) => a - b)
    const h = (s.length - 1) * p
    const lo = Math.floor(h)
    return s[lo] + (s[Math.min(s.length - 1, lo + 1)] - s[lo]) * (h - lo)
  }
  const column = (g: number) => fit.draws.map((d) => d[g])
  const mean = BART_GRID.map((_, g) => column(g).reduce((a, v) => a + v, 0) / fit.draws.length)
  const lower = BART_GRID.map((_, g) => quantile(column(g), 0.05))
  const upper = BART_GRID.map((_, g) => quantile(column(g), 0.95))
  const truth = BART_GRID.map(bartTruth)
  const stride = Math.max(1, Math.floor(fit.draws.length / 20))
  return {
    x,
    y,
    mean,
    lower,
    upper,
    samples: fit.draws.filter((_, s) => s % stride === 0).slice(0, 20),
    sigma: fit.sigma,
    meanLeaves: fit.meanLeaves,
    acceptance: fit.acceptance,
    mse: truth.reduce((a, v, g) => a + (v - mean[g]) ** 2, 0) / truth.length,
    coverage: truth.filter((v, g) => v >= lower[g] && v <= upper[g]).length / truth.length,
  }
}

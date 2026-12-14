/**
 * Expectation propagation on Minka's clutter problem, one site update at a time, composed from omai-engine's message
 * passing: the seeded problem (`clutterProblem`), its factor graph (`clutterGraph`), the exact posterior on a grid
 * (`clutterPosterior`) and a serial EP run with one factor per step (`epAlgorithm`). Each frame keeps what a walk
 * through the update needs: the site just revised, the posterior after it and the cavity it was formed from; the
 * moment-matched tilted distribution (by the trapezoid rule on a grid) and the EP estimate of log Z are computed for
 * the frame on show only (`frameDetails`), since they cost a quadrature per site.
 */
import { normal } from 'omai-engine/dists'
import {
  clutterGraph,
  clutterPosterior,
  clutterProblem,
  epAlgorithm,
  evidenceOf,
  gaussianMoments,
  momentProjection,
  type ClutterProblem,
  type CompiledGraph,
  type MpState,
} from 'omai-engine/message-passing'
import { trapezoid } from 'omai-engine/numerics/quadrature'
import { keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

export type Gaussian = { mean: number; variance: number }

/** One frame of the walk-through: the prior (site -1), then one frame per site update. */
export type ClutterFrame = {
  /** The observation whose site was revised, or -1 for the prior. */
  site: number
  /** Completed sweeps before this update. */
  sweep: number
  posterior: Gaussian
  /** The cavity q without site i, before the update (null for the prior). */
  cavity: Gaussian | null
  /** The engine state after the update, for {@link frameDetails}. */
  state: MpState
}

export type ClutterWalk = {
  problem: ClutterProblem
  graph: CompiledGraph
  frames: ClutterFrame[]
  exact: { x: readonly number[]; density: readonly number[]; mean: number; sd: number; logEvidence: number }
}

const PRIOR_VAR = 100
const CLUTTER_VAR = 10

/** The likelihood of observation y at each θ: (1 − w) N(y; θ, 1) + w N(y; 0, a), as numbers on a grid. */
export function clutterFactor(y: number, weight: number, thetas: readonly number[]): number[] {
  const good = toFlat(normal(y, 1).prob([...thetas]))
  const clutter = item(normal(0, Math.sqrt(CLUTTER_VAR)).prob(y))
  return good.map((g) => (1 - weight) * g + weight * clutter)
}

/** Mean and variance of a Gaussian times the factor of observation y, by the trapezoid rule on a wide grid. */
function tiltedMoments(cavity: Gaussian, y: number, weight: number): Gaussian {
  const sd = Math.sqrt(cavity.variance)
  const lo = Math.min(cavity.mean - 10 * sd, y - 10)
  const hi = Math.max(cavity.mean + 10 * sd, y + 10)
  const thetas = toFlat(linspace(lo, hi, 2001))
  const dx = (thetas[1] ?? 0) - (thetas[0] ?? 0)
  const cav = toFlat(normal(cavity.mean, sd).prob(thetas))
  const fac = clutterFactor(y, weight, thetas)
  const raw = cav.map((c, i) => c * (fac[i] ?? 0))
  const z = item(trapezoid(raw, { dx }))
  const mean =
    item(
      trapezoid(
        raw.map((r, i) => r * (thetas[i] ?? 0)),
        { dx },
      ),
    ) / z
  const second =
    item(
      trapezoid(
        raw.map((r, i) => r * (thetas[i] ?? 0) ** 2),
        { dx },
      ),
    ) / z
  return { mean, variance: second - mean ** 2 }
}

/** Natural parameters [h, J] summed over messages, skipping `skip`. */
function sumEta(messages: readonly (readonly number[])[], skip = -1): number[] {
  let h = 0
  let j = 0
  for (const [k, m] of messages.entries()) {
    if (k === skip) continue
    h += m[0] ?? 0
    j += m[1] ?? 0
  }
  return [h, j]
}

/**
 * The walk-through: n seeded points (the good ones around 2) with clutter weight w, EP site by site with damping, for
 * at most `sweeps` sweeps (fewer when EP converges).
 */
export function clutterWalk(n: number, weight: number, damping: number, seed: number, sweeps = 30): ClutterWalk {
  const problem = clutterProblem(keyFromPath(seed, 'lab/clutter'), {
    n,
    weight,
    truth: 2,
    clutterVariance: CLUTTER_VAR,
    priorVariance: PRIOR_VAR,
  })
  const graph = clutterGraph(problem)
  const algorithm = epAlgorithm(graph, { granularity: 'factor', damping, maxSweeps: sweeps })
  const frames: ClutterFrame[] = []
  for (const { state } of iterate(algorithm, { maxSteps: (n + 1) * sweeps })) {
    const edge = state.sent[0]
    if (edge === undefined) continue
    // Edge e joins factor e to x: factor 0 is the prior, factor i + 1 is observation i.
    const factor = graph.edges[edge]?.factor ?? 0
    const posterior = gaussianMoments(sumEta(state.messages))
    if (factor === 0) {
      if (frames.length === 0) frames.push({ site: -1, sweep: 0, posterior, cavity: null, state })
      continue
    }
    const cavity = gaussianMoments(sumEta(state.messages, edge))
    frames.push({ site: factor - 1, sweep: state.sweeps, posterior, cavity, state })
  }
  const post = clutterPosterior(problem)
  return {
    problem,
    graph,
    frames,
    exact: { x: post.x, density: post.density, mean: post.mean, sd: post.sd, logEvidence: post.logEvidence },
  }
}

/** The tilted moments (null for the prior or an improper cavity) and EP's estimate of log p(x) at one frame. */
export function frameDetails(walk: ClutterWalk, frame: ClutterFrame): { tilted: Gaussian | null; logEvidence: number } {
  const y = walk.problem.ys[frame.site]
  const tilted =
    frame.cavity && y !== undefined && frame.cavity.variance > 0
      ? tiltedMoments(frame.cavity, y, walk.problem.weight)
      : null
  return { tilted, logEvidence: evidenceOf(walk.graph, { projection: momentProjection }, frame.state) }
}

/** The density of a Gaussian on a grid, NaN where it is improper. */
export function gaussianOn(thetas: readonly number[], g: Gaussian): number[] {
  if (!(Number.isFinite(g.mean) && g.variance > 0)) return thetas.map(() => Number.NaN)
  return toFlat(normal(g.mean, Math.sqrt(g.variance)).prob([...thetas]))
}

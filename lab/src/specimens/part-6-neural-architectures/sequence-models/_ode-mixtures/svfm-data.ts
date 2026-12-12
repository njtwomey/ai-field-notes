/**
 * Seeded data of the stochastic vector field mixture pages (Twomey, Kozłowski & Santos-Rodríguez, 2020): the 1-d
 * failure cases of fig. 1, moons, nested circles and XOR from omai generators, and synthetic walks in a house standing
 * in for the paper's behavioural data (§4.1.2), each as a run's data (classification, end point or forecast). Plain
 * data in, plain arrays out, so the worker builds it from the settings.
 */
import { generate } from 'omai-engine/data'
import { circles, moons, xor } from 'omai-engine/datasets'
import { foldIn, keyFromPath, normal, uniform, type Key } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

export type FailureKind = 'crossing' | 'splitting' | 'scaling'
export type ClassSet = 'moons' | 'circles' | 'xor'
export type TimeOfDay = 'day' | 'night' | 'mixed'

/** What a run trains on, as plain data. */
export type DataSpec =
  | { kind: 'failure'; case: FailureKind; n: number; seed: number }
  | { kind: 'classes'; set: ClassSet; n: number; seed: number }
  | { kind: 'walks'; n: number; timeOfDay: TimeOfDay; context: boolean; seed: number }

/** A run's data: starts x [n × dim] with class labels, end targets or paths, and the groups points are coloured by. */
export type SvfmRunData = {
  x: Float64Array
  n: number
  dim: number
  labels?: Int32Array
  /** End targets [n × dim]. */
  y?: Float64Array
  /** Observed paths [n × M × dim] at pathTimes. */
  paths?: Float64Array
  pathTimes?: number[]
  /** Inputs beside the state [n × contextDim]. */
  context?: Float64Array
  contextDim?: number
  groups?: Int32Array
}

const keyOf = (seed: number, ...path: (string | number)[]): Key => keyFromPath(seed, 'lab', 'svfm', ...path)
const draws = (v: Parameters<typeof toFlat>[0]) => Float64Array.from(toFlat(v))

/**
 * A 1-d failure case of a neural ODE (fig. 1): starts x(0) and targets x(1). Crossing: x(0) ≈ ∓1 and x(1) = −x(0).
 * Splitting: x(0) ≈ 0 and x(1) ≈ ±1 with equal probability. Scaling: x(0) ≈ −1 and x(1) = x(0) + L with
 * log L ~ N(log 2, 0.25²). The jitter on the starts (and on the splitting targets) has standard deviation 0.05.
 */
export function odeFailureCase(key: Key, kind: FailureKind, n: number): { x: Float64Array; y: Float64Array } {
  const u = draws(uniform(foldIn(key, 0), [n]))
  const e = draws(normal(foldIn(key, 1), [2 * n]))
  const x = new Float64Array(n)
  const y = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    const branch = u[i] < 0.5 ? -1 : 1
    const a = 0.05 * e[2 * i]
    const b = e[2 * i + 1]
    if (kind === 'crossing') {
      x[i] = branch + a
      y[i] = -x[i]
    } else if (kind === 'splitting') {
      x[i] = a
      y[i] = branch + 0.05 * b
    } else {
      x[i] = -1 + a
      y[i] = x[i] + 2 * Math.exp(0.25 * b)
    }
  }
  return { x, y }
}

/** The end-point task of 1-d starts and targets: groups split the points by the side of 0 they start (or end) on. */
function endpointTask(x: Float64Array, y: Float64Array): SvfmRunData {
  const both = (a: Float64Array) => a.some((v) => v < 0) && a.some((v) => v > 0)
  const by = both(x) ? x : both(y) ? y : null
  const groups = Int32Array.from(x, (_, i) => (by ? (by[i] < 0 ? 0 : 1) : 0))
  return { x, n: x.length, dim: 1, y, groups }
}

/** Moons, nested circles or XOR (omai generators), as a classification task. */
function classTask(key: Key, set: ClassSet, n: number): SvfmRunData {
  const d =
    set === 'moons'
      ? generate(moons, { knobs: { n, noise: 0.1, spacing: 'random' }, key }).data
      : set === 'circles'
        ? generate(circles, { knobs: { n, noise: 0.05, factor: 0.5 }, key }).data
        : generate(xor, { knobs: { n, separation: 1, noise: 0.35 }, key }).data
  const labels = Int32Array.from(toFlat(d.y), (v) => Math.round(v))
  return { x: draws(d.x), n: labels.length, dim: 2, labels, groups: labels }
}

// ── Walks in a house (a synthetic stand-in for the paper's LiDAR and SLAM recordings) ───────────────────────────────

/** A point in metres. */
export type FloorPoint = readonly [number, number]

/** The house the walks happen in (metres; x to the right, y up). */
export type Floorplan = {
  width: number
  height: number
  /** Wall segments [x₁, y₁, x₂, y₂]. */
  walls: readonly (readonly [number, number, number, number])[]
  /** Furniture and stair treads, as segments. */
  furniture: readonly (readonly [number, number, number, number])[]
  rooms: readonly { name: string; at: FloorPoint }[]
  /** Where every walk starts (the sofa). */
  origin: FloorPoint
  targets: readonly { name: string; at: FloorPoint }[]
}

export const FLOORPLAN: Floorplan = {
  width: 12,
  height: 7,
  walls: [
    [0, 0, 12, 0],
    [12, 0, 12, 7],
    [12, 7, 0, 7],
    [0, 7, 0, 6.6],
    [0, 5.4, 0, 0],
    [0, 4.5, 3.0, 4.5],
    [4.4, 4.5, 5, 4.5],
    [5, 0, 5, 1.4],
    [5, 2.7, 5, 4.5],
    [5, 4.5, 8.5, 4.5],
    [8.5, 0, 8.5, 1.8],
    [8.5, 3.2, 8.5, 7],
  ],
  furniture: [
    [0.3, 0.8, 1.0, 0.8],
    [1.0, 0.8, 1.0, 2.6],
    [1.0, 2.6, 0.3, 2.6],
    [0.3, 2.6, 0.3, 0.8],
    [6.2, 3.4, 7.8, 3.4],
    [7.8, 3.4, 7.8, 4.2],
    [7.8, 4.2, 6.2, 4.2],
    [6.2, 4.2, 6.2, 3.4],
    [11.3, 0.4, 11.3, 6.6],
    ...Array.from({ length: 6 }, (_, i) => [7.4 + 0.18 * i, 4.9, 7.4 + 0.18 * i, 6.8] as const),
  ],
  rooms: [
    { name: 'living room', at: [2.5, 0.4] },
    { name: 'hall', at: [2.4, 6.6] },
    { name: 'study', at: [6.8, 0.4] },
    { name: 'stairs', at: [6.5, 6.6] },
    { name: 'kitchen', at: [10, 0.4] },
  ],
  origin: [1.6, 1.7],
  targets: [
    { name: 'front door', at: [0.45, 6.0] },
    { name: 'kitchen', at: [10.6, 4.4] },
    { name: 'landing', at: [6.9, 5.8] },
    { name: 'study', at: [6.8, 1.4] },
  ],
}

/** The doorways each route passes, with the spread of where a walker crosses them. */
const ROUTES: readonly (readonly { at: FloorPoint; sd: FloorPoint }[])[] = [
  [
    { at: [3.7, 4.5], sd: [0.25, 0.05] },
    { at: [2.2, 5.9], sd: [0.25, 0.2] },
  ],
  [
    { at: [5.0, 2.05], sd: [0.05, 0.25] },
    { at: [8.5, 2.5], sd: [0.05, 0.25] },
  ],
  [
    { at: [3.7, 4.5], sd: [0.25, 0.05] },
    { at: [5.0, 5.6], sd: [0.2, 0.25] },
  ],
  [{ at: [5.0, 2.05], sd: [0.05, 0.25] }],
]

/** By night the landing (0.9) and the kitchen (0.1); by day the four targets in turn. */
const NIGHT = [0, 0.1, 0.9, 0]

/** A Catmull–Rom curve through the points, with its cumulative arc length. */
function smoothPath(points: readonly FloorPoint[], perSegment = 24) {
  const pts = [points[0], ...points, points[points.length - 1]]
  const out: [number, number][] = []
  for (let i = 1; i + 2 < pts.length; i++) {
    const [p0, p1, p2, p3] = [pts[i - 1], pts[i], pts[i + 1], pts[i + 2]]
    for (let k = 0; k < perSegment; k++) {
      const t = k / perSegment
      const t2 = t * t
      const t3 = t2 * t
      const at = (j: 0 | 1) =>
        0.5 *
        (2 * p1[j] +
          (-p0[j] + p2[j]) * t +
          (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2 +
          (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3)
      out.push([at(0), at(1)])
    }
  }
  const last = points[points.length - 1]
  out.push([last[0], last[1]])
  const cum = [0]
  for (let i = 1; i < out.length; i++)
    cum.push(cum[i - 1] + Math.hypot(out[i][0] - out[i - 1][0], out[i][1] - out[i - 1][1]))
  return { out, cum }
}

/** Whether walk i happens at night. */
export const atNight = (timeOfDay: TimeOfDay, i: number) =>
  timeOfDay === 'night' || (timeOfDay === 'mixed' && i % 2 === 1)

/**
 * Walks from the sofa to the front door, the kitchen, the landing or the study through the doorways, 51 samples over
 * 10 s each: walking speed varies by walk, walkers ease in and out, three in ten pause on the way, and they stay at the
 * target once there (positions jittered by 3 cm). By day the targets come in turn; by night the landing 0.9 and the
 * kitchen 0.1. The walk, its target and its hour of the day.
 */
export function floorplanWalks(key: Key, n: number, timeOfDay: TimeOfDay, samples = 51, duration = 10) {
  const M = samples
  const hourU = draws(uniform(foldIn(key, 0), [n]))
  const targetU = draws(uniform(foldIn(key, 1), [n]))
  const jitter = draws(normal(foldIn(key, 2), [n * 8]))
  const timing = draws(uniform(foldIn(key, 3), [n * 4]))
  const pauseU = draws(uniform(foldIn(key, 4), [n]))
  const noise = draws(normal(foldIn(key, 5), [n * 2 * M]))
  const paths = new Float64Array(n * M * 2)
  const targets = new Int32Array(n)
  const hours = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    const night = atNight(timeOfDay, i)
    hours[i] = night ? (22 + 8 * hourU[i]) % 24 : 8 + 12 * hourU[i]
    let target = i % 4
    if (night) {
      let acc = 0
      target = 3
      for (let k = 0; k < 4; k++) {
        acc += NIGHT[k]
        if (targetU[i] < acc) {
          target = k
          break
        }
      }
    }
    targets[i] = target
    let q = i * 8
    const g = () => jitter[q++]
    const origin: FloorPoint = [FLOORPLAN.origin[0] + 0.1 * g(), FLOORPLAN.origin[1] + 0.1 * g()]
    const goal = FLOORPLAN.targets[target].at
    const end: FloorPoint = [goal[0] + 0.12 * g(), goal[1] + 0.12 * g()]
    const via = ROUTES[target].map((p) => [p.at[0] + p.sd[0] * g(), p.at[1] + p.sd[1] * g()] as const)
    const { out, cum } = smoothPath([origin, ...via, end])
    const L = cum[cum.length - 1]
    const r = timing.subarray(4 * i, 4 * i + 4)
    const delay = 0.6 * r[1]
    const pauseLength = r[2] < 0.3 ? 0.5 + 1.0 * r[3] : 0
    const pauseAt = 0.25 + 0.5 * pauseU[i]
    const speed = Math.max(0.9 + 0.5 * r[0], L / (0.92 * duration - delay - pauseLength))
    const moving = L / speed
    for (let j = 0; j < M; j++) {
      const t = (j / (M - 1)) * duration - delay
      const tp = pauseAt * moving
      const tau = t <= 0 ? 0 : t < tp ? t : t < tp + pauseLength ? tp : t - pauseLength
      const s = Math.min(1, tau / moving)
      const arc = L * s * s * (3 - 2 * s)
      let k = 1
      while (k < cum.length - 1 && cum[k] < arc) k++
      const span = cum[k] - cum[k - 1] || 1
      const a = Math.min(1, Math.max(0, (arc - cum[k - 1]) / span))
      const at = (i * M + j) * 2
      paths[at] = out[k - 1][0] + a * (out[k][0] - out[k - 1][0]) + 0.03 * noise[(i * M + j) * 2]
      paths[at + 1] = out[k - 1][1] + a * (out[k][1] - out[k - 1][1]) + 0.03 * noise[(i * M + j) * 2 + 1]
    }
  }
  return { paths, M, targets, hours }
}

/** The forecasting task of walks: start at the first sample, follow the path; the hour (cyclic) as context if asked. */
function walkTask(key: Key, n: number, timeOfDay: TimeOfDay, context: boolean): SvfmRunData {
  const w = floorplanWalks(key, n, timeOfDay)
  const x = Float64Array.from({ length: 2 * n }, (_, q) => w.paths[Math.floor(q / 2) * w.M * 2 + (q % 2)])
  const ctx = Float64Array.from({ length: 2 * n }, (_, q) => {
    const angle = (2 * Math.PI * w.hours[Math.floor(q / 2)]) / 24
    return q % 2 === 0 ? Math.cos(angle) : Math.sin(angle)
  })
  return {
    x,
    n,
    dim: 2,
    paths: w.paths,
    pathTimes: Array.from({ length: w.M }, (_, j) => j / (w.M - 1)),
    ...(context ? { context: ctx, contextDim: 2 } : {}),
    groups: w.targets,
  }
}

/** The data of a spec. */
export function buildData(spec: DataSpec): SvfmRunData {
  if (spec.kind === 'failure') {
    const d = odeFailureCase(keyOf(spec.seed, 'failure', spec.case), spec.case, spec.n)
    return endpointTask(d.x, d.y)
  }
  if (spec.kind === 'classes') return classTask(keyOf(spec.seed, 'classes', spec.set), spec.set, spec.n)
  return walkTask(keyOf(spec.seed, 'walks', spec.timeOfDay), spec.n, spec.timeOfDay, spec.context)
}

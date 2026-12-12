/**
 * Counterfactual explanations (omai-engine/explain): an MLP trained on the feasibility task (two classes joined by a
 * corridor of data, empty space between them) and a pinned point explained by Wachter et al.'s search
 * (`wachterAlgorithm`, its iterates drawn), DiCE (`diverseCounterfactuals`) and FACE (`faceCounterfactual`). Wachter
 * and DiCE take the shortest changes, which cross the boundary where no data lie; FACE walks from data point to data
 * point through dense regions. A second figure steps Growing Spheres' shells (`growingSpheresAlgorithm`).
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, contours, heatmap, lines, points, type Layer, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Backdrop,
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useOverlay,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import {
  diverseCounterfactuals,
  faceCounterfactual,
  growingSpheresAlgorithm,
  medianAbsoluteDeviations,
  wachterAlgorithm,
  type ActionConstraints,
} from 'omai-engine/explain'
import { keyFromPath } from 'omai-engine/random'
import { gaussianKde } from 'omai-engine/stats'
import { sigmoid, tensor, toArray, toFlat, type Tensor } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { slot } from '@lab/kit/plot/data'
import { feasibilityTask } from './feasibility'
import { fmt, useTrainedMlp } from './mlp'
import { MlpTrainRow } from './mlp-controls'
import { mlpForward, mlpModel, mlpProbability, type Mlp, type MlpSetup } from './network'

const XR: [number, number] = [-3, 3]
const YR: [number, number] = [-2.2, 2.4]
const GX = Array.from({ length: 61 }, (_, i) => XR[0] + ((XR[1] - XR[0]) * i) / 60)
const GY = Array.from({ length: 47 }, (_, i) => YR[0] + ((YR[1] - YR[0]) * i) / 46)
const GRID = GY.flatMap((y) => GX.map((x) => [x, y]))

type Setup = { n: number; seed: number; width: number; steps: number }
type Point = readonly [number, number]

const rowsOf = (X: Tensor) => toArray(X) as number[][]

/** A click on a chart, in data coordinates. */
function Pick({ onPick }: { onPick: (p: Point) => void }) {
  const { dataOf } = useOverlay()
  return <Backdrop onPointerDown={(e) => onPick(dataOf(e))} cursor="pointer" />
}

/** Points split by class, one set per class in its palette slot. */
const byClass = (t: ReturnType<typeof useTokens>, x: readonly number[][], y: readonly number[], size = 5): PointSet[] =>
  [0, 1]
    .map((k) => ({
      name: `y = ${k}`,
      x: x.filter((_, i) => y[i] === k).map((p) => p[0]),
      y: x.filter((_, i) => y[i] === k).map((p) => p[1]),
      colour: slot(t, k),
      size,
      opacity: 0.7,
    }))
    .filter((s) => s.x.length > 0)

const planeAxes = {
  aspect: 'equal' as const,
  x: { label: 'x₁', limits: XR },
  y: { label: 'x₂', limits: YR },
}

export function CounterfactualShowcase() {
  const t = useTokens()
  const { values, set } = useParams({
    n: 300,
    seed: 0,
    width: 16,
    steps: 600,
    k: 8,
    density: 0.25,
    prediction: 0.75,
    fixX1: false as boolean,
    fixX2: false as boolean,
    wachter: true as boolean,
    dice: true as boolean,
    face: true as boolean,
  })
  const current: Setup = { n: values.n, seed: values.seed, width: values.width, steps: values.steps }
  const [trained, setTrained] = useState<Setup | null>(null)
  const stale = trained !== null && JSON.stringify(trained) !== JSON.stringify(current)
  const shown = trained ?? current
  const data = useMemo(() => feasibilityTask(shown.seed, { n: shown.n }), [shown.seed, shown.n])
  const X = data.x
  const y = data.y
  const n = y.length
  const setup = useMemo(
    (): MlpSetup | null =>
      trained && {
        data: feasibilityTask(trained.seed, { n: trained.n }),
        inputs: 2,
        width: trained.width,
        depth: 2,
        activation: 'tanh',
        steps: trained.steps,
        rate: 0.02,
        l2: 1e-3,
        seed: trained.seed,
      },
    [trained],
  )
  const mlp = useTrainedMlp(setup)
  const net = mlp.net
  // The query: a pinned row, else the class-0 row nearest the left blob's centre.
  const [pinned, setPinned] = useState<number | null>(null)
  const fallback = useMemo(() => {
    let best = 0
    let bd = Number.POSITIVE_INFINITY
    X.forEach((p, i) => {
      const dd = (p[0] + 1.6) ** 2 + (p[1] - 0.6) ** 2
      if (y[i] === 0 && dd < bd) [best, bd] = [i, dd]
    })
    return best
  }, [X, y])
  const focus = pinned !== null && pinned < n ? pinned : fallback
  const query = useMemo((): Point => [X[focus][0], X[focus][1]], [X, focus])
  const immutable = useMemo(
    () => [values.fixX1 ? 0 : -1, values.fixX2 ? 1 : -1].filter((i) => i >= 0),
    [values.fixX1, values.fixX2],
  )
  const scales = useMemo(() => medianAbsoluteDeviations(X), [X])

  // The model's P(y = 1) over the plane and at the data.
  const field = useMemo(() => {
    if (!net) return null
    const p = mlpProbability(net, GRID)
    return GY.map((_, r) => p.slice(r * GX.length, (r + 1) * GX.length))
  }, [net])
  const probability = useMemo(() => (net ? mlpProbability(net, X) : null), [net, X])
  const tp = values.prediction
  // The class the query does not have is the one wanted.
  const desired = probability && probability[focus] >= 0.5 ? 0 : 1
  const accept = useCallback((p: number) => (desired === 1 ? p >= tp : p <= 1 - tp), [desired, tp])
  // Relative KDE density (to the densest data point), for the end points' readouts.
  const kde = useMemo(() => {
    const k = gaussianKde(X)
    const top = Math.max(...toFlat(k.logpdf(X)))
    return (P: number[][]) =>
      P.length === 0 ? [] : Array.from(toFlat(k.logpdf(P)), (l) => Math.min(1, Math.exp(l - top)))
  }, [X])

  const faceResult = useMemo(() => {
    if (!net) return null
    const predict = (Z: Tensor) => tensor(mlpProbability(net, rowsOf(Z)))
    return (
      faceCounterfactual(predict, [...query], X, {
        accept,
        kNeighbors: values.k,
        densityQuantile: values.density,
        scales,
      }) ?? 'none'
    )
  }, [net, query, X, accept, values.k, values.density, scales])

  const gradientMethods = useMemo(() => {
    if (!net) return null
    // In logit space, where a saturated network still has gradients: target ±logit(t_p).
    const target = (desired === 1 ? 1 : -1) * Math.log(tp / (1 - tp))
    const path: Point[] = []
    let last: { point: Float64Array; value: number } | null = null
    for (const { state } of iterate(
      wachterAlgorithm(mlpModel(net), [...query], { target, tolerance: 0.2, scales, immutable, maxIterations: 80 }),
      { maxSteps: 20 * 80 },
    )) {
      path.push([state.point[0], state.point[1]])
      last = state
    }
    const stride = Math.max(1, Math.ceil(path.length / 150))
    const wachter = {
      path: path.filter((_, i) => i % stride === 0 || i === path.length - 1),
      counterfactual: last ? ([last.point[0], last.point[1]] as Point) : query,
    }
    const dice = diverseCounterfactuals((v) => sigmoid(mlpForward(net, v)), [...query], {
      count: 3,
      desired: desired === 1 ? 1 : 0,
      scales,
      maxIterations: 300,
      key: keyFromPath(focus, 'lab/explain/dice'),
    })
    return { wachter, dice: dice.points.map((p): Point => [p[0], p[1]]) }
  }, [net, query, desired, tp, scales, immutable, focus])
  const gm = gradientMethods
  const facePath =
    faceResult && faceResult !== 'none' ? [query, ...faceResult.path.map((i): Point => [X[i][0], X[i][1]])] : null

  // Densities and probabilities at each method's end point.
  const ends = useMemo(() => {
    if (!net) return []
    const list: { name: string; at: Point }[] = []
    if (gm) list.push({ name: 'Wachter', at: gm.wachter.counterfactual })
    if (gm) gm.dice.forEach((r, k) => list.push({ name: `DiCE ${k + 1}`, at: r }))
    if (faceResult && faceResult !== 'none')
      list.push({ name: 'FACE', at: [faceResult.counterfactual[0], faceResult.counterfactual[1]] })
    const P = list.map((e) => [...e.at])
    const dens = kde(P)
    const prob = mlpProbability(net, P)
    return list.map((e, k) => ({
      ...e,
      density: dens[k],
      probability: prob[k],
      distance: Math.hypot(e.at[0] - query[0], e.at[1] - query[1]),
    }))
  }, [gm, faceResult, net, kde, query])

  const select = ([px, py]: Point) => {
    let best = 0
    let bd = Number.POSITIVE_INFINITY
    X.forEach((p, i) => {
      const dd = (p[0] - px) ** 2 + (p[1] - py) ** 2
      if (dd < bd) [best, bd] = [i, dd]
    })
    setPinned((old) => (old === best ? null : best))
  }

  const build = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (field) {
        layers.push(
          heatmap(field, {
            x: GX,
            y: GY,
            ramp: 'rdbu',
            range: [0, 1],
            opacity: 0.35,
            colourBar: false,
            label: 'P(y = 1)',
          }),
        )
        layers.push(
          contours(field, { x: GX, y: GY, levels: [0.5], colour: t.fg, width: 1.5, labels: false, name: 'P = 0.5' }),
        )
      }
      layers.push(points(byClass(t, X, y)))
      if (values.wachter && gm)
        layers.push(
          lines([
            {
              name: 'Wachter',
              x: gm.wachter.path.map((p) => p[0]),
              y: gm.wachter.path.map((p) => p[1]),
              colour: slot(t, 3),
              width: 2,
            },
          ]),
          points([
            {
              name: 'Wachter',
              x: [gm.wachter.counterfactual[0]],
              y: [gm.wachter.counterfactual[1]],
              colour: slot(t, 3),
              size: 11,
            },
          ]),
        )
      if (values.dice && gm && gm.dice.length > 0)
        layers.push(
          lines([
            {
              name: 'DiCE',
              x: gm.dice.flatMap((r) => [query[0], r[0], Number.NaN]),
              y: gm.dice.flatMap((r) => [query[1], r[1], Number.NaN]),
              colour: slot(t, 4),
              dash: 'dashed',
              width: 1.5,
            },
          ]),
          points([
            {
              name: 'DiCE',
              x: gm.dice.map((r) => r[0]),
              y: gm.dice.map((r) => r[1]),
              colour: slot(t, 4),
              size: 10,
              symbol: 'triangle',
            },
          ]),
        )
      if (values.face && facePath)
        layers.push(
          lines([
            {
              name: 'FACE',
              x: facePath.map((p) => p[0]),
              y: facePath.map((p) => p[1]),
              colour: slot(t, 5),
              width: 2.5,
              markers: true,
            },
          ]),
        )
      layers.push(points([{ name: 'query x', x: [query[0]], y: [query[1]], colour: t.fg, size: 13 }]))
      return cartesian(layers, { figure: fig, ...planeAxes })
    },
    [field, X, y, values.wachter, values.dice, values.face, gm, facePath, query, t],
  )

  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="Shortest change against feasible path"
        purpose="Wachter et al. and DiCE find the nearest points the model classifies otherwise, which can lie where no data are; FACE only moves along short edges between data points, weighted to prefer dense regions, so its counterfactual is a real, reachable example."
        controls={
          <div className="flex w-full flex-col gap-3">
            <ControlPanel title="1 · data and model" columns={4}>
              <NumberField
                label="points n"
                value={values.n}
                onChange={(v) => set({ n: v })}
                min={60}
                max={2000}
                step={20}
                integer
                ladder={[200, 300, 600]}
              />
              <NumberField
                label="seed"
                value={values.seed}
                onChange={(v) => set({ seed: v })}
                min={0}
                max={20}
                step={1}
                integer
              />
              <NumberField
                label="hidden units"
                value={values.width}
                onChange={(v) => set({ width: v })}
                min={2}
                max={64}
                step={1}
                integer
                ladder={[8, 16, 32]}
              />
              <NumberField
                label="Adam steps"
                value={values.steps}
                onChange={(v) => set({ steps: v })}
                min={1}
                max={5000}
                step={50}
                integer
                ladder={[300, 600, 1500]}
              />
            </ControlPanel>
            <ControlPanel title="2 · FACE graph and targets" columns={3}>
              <NumberField
                label="neighbours k"
                value={values.k}
                onChange={(v) => set({ k: v })}
                min={2}
                max={30}
                step={1}
                integer
              />
              <NumberField
                label="density quantile t_d"
                value={values.density}
                onChange={(v) => set({ density: v })}
                min={0}
                max={0.9}
                step={0.01}
              />
              <NumberField
                label="target probability t_p"
                value={values.prediction}
                onChange={(v) => set({ prediction: v })}
                min={0.5}
                max={0.99}
                step={0.01}
              />
            </ControlPanel>
            <ControlPanel title="3 · actionability (Wachter)" columns={2}>
              <Toggle label="x₁ immutable" value={values.fixX1} onChange={(v) => set({ fixX1: v })} />
              <Toggle label="x₂ immutable" value={values.fixX2} onChange={(v) => set({ fixX2: v })} />
            </ControlPanel>
            <ControlPanel title="4 · show" columns={3}>
              <Toggle label="Wachter" value={values.wachter} onChange={(v) => set({ wachter: v })} />
              <Toggle label="DiCE" value={values.dice} onChange={(v) => set({ dice: v })} />
              <Toggle label="FACE" value={values.face} onChange={(v) => set({ face: v })} />
            </ControlPanel>
            <MlpTrainRow
              trained={trained !== null}
              stale={stale}
              mlp={mlp}
              onTrain={() => setTrained({ ...current })}
            />
          </div>
        }
        readouts={[
          {
            label: `query: row ${focus}${pinned === null ? ' (click a point to pin another)' : ''}`,
            value: `(${fmt(query[0])}, ${fmt(query[1])})`,
          },
          { label: 'P(y = 1) at x', value: probability ? fmt(probability[focus]) : '—' },
          {
            label: 'FACE path',
            value: faceResult
              ? faceResult === 'none'
                ? 'no reachable candidate'
                : `${faceResult.path.length} steps, cost ${fmt(faceResult.cost)}`
              : '—',
          },
          ...ends.map((e) => ({
            label: `${e.name}: P(y = 1) · distance · relative density`,
            value: `${fmt(e.probability, 2)} · ${fmt(e.distance, 2)} · ${fmt(e.density, 2)}`,
          })),
        ]}
        caption={`Data: ${n} points (seeded): class 0 (left blob) and class 1 (right blob) joined by a corridor of data along a lower arc; the space between the blobs is empty. Press Train to fit a 2 → ${shown.width} → ${shown.width} → 1 tanh MLP by Adam in the worker; the background is its P(y = 1) with the 0.5 boundary in ink. Click a point to make it the query (click it again to unpin). Wachter's search (its iterates) minimises λ(logit − logit t_p)² plus the L1 distance in units of each feature's median absolute deviation by proximal gradient steps, doubling λ until the logit is within 0.2 of its target (on the logit, so a saturated network still has a gradient); the immutable switches fix features for it. DiCE finds three counterfactuals at once, trading validity, proximity and a determinantal diversity term. FACE builds the k-nearest-neighbour graph of x and the data, weighs each edge by its length over the k-NN density at its midpoint, and takes the cheapest path by Dijkstra's algorithm to a point with P ≥ t_p whose density is at least the t_d quantile of the data's. Raise t_d to push FACE's end point into denser data. The readouts give each end point's P(y = 1), its distance from x and its Gaussian-KDE density relative to the densest data point: the gradient methods stop in the empty gap.`}
      >
        <ResponsiveChart aspect={1.3} build={build} overlay={<Pick onPick={select} />} />
      </FigureFrame>
      <GrowingSpheresFigure net={net} query={query} focus={focus} X={X} immutable={immutable} desired={desired} />
    </>
  )
}

// ── Growing Spheres ──────────────────────────────────────────────────────────────────────────────────────────────────

interface Shell {
  inner: number
  outer: number
  samples: number[][]
  classes: number[]
  enemies: number
}

function GrowingSpheresFigure({
  net,
  query,
  focus,
  X,
  immutable,
  desired,
}: {
  net: Mlp | null
  query: Point
  focus: number
  X: number[][]
  immutable: number[]
  desired: number
}) {
  const t = useTokens()
  const { values, set } = useParams({ radius: 0.4, samples: 300 })
  const { radius, samples } = values
  const result = useMemo(() => {
    if (!net) return null
    // Every batch of samples the search classifies is one ball or shell: record it with the bounds it was drawn in.
    // Written by `predict` while the search runs (a cast, so the loop does not narrow it to null).
    let batch = null as { rows: number[][]; classes: number[] } | null
    const predict = (Z: Tensor) => {
      const rows = rowsOf(Z)
      const classes = mlpProbability(net, rows).map((p) => (p > 0.5 ? 1 : 0))
      if (rows.length > 1) batch = { rows, classes }
      return tensor(classes)
    }
    const constraints: ActionConstraints = { immutable }
    const shells: Shell[] = []
    let prev: { lo: number; radius: number } | null = null
    let final: { enemy: readonly number[] | null; sparse: readonly number[] } = { enemy: null, sparse: query }
    for (const { state } of iterate(
      growingSpheresAlgorithm(predict, [...query], {
        accept: (p) => p === desired,
        radius,
        nSamples: samples,
        constraints,
        key: keyFromPath(focus, 'lab/explain/growing-spheres'),
      }),
      { maxSteps: 1000 },
    )) {
      const drawn = batch
      if (prev && drawn) {
        shells.push({
          inner: prev.lo,
          outer: prev.lo + prev.radius,
          samples: drawn.rows,
          classes: drawn.classes,
          enemies: drawn.classes.filter((c) => c === desired).length,
        })
      }
      batch = null
      prev = { lo: state.lo, radius: state.radius }
      final = { enemy: state.found?.p ?? null, sparse: state.point }
    }
    return { shells, ...final, evaluations: shells.reduce((s, l) => s + l.samples.length, 0) }
  }, [net, query, focus, radius, samples, immutable, desired])
  const shells = result?.shells ?? []
  const pb = usePlayback(Math.max(1, shells.length), { fps: 2 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [result, pause, seek])
  const step = Math.min(pb.frame, Math.max(0, shells.length - 1))
  const last = shells[step]
  const finalStep = step === shells.length - 1
  const circle = useCallback(
    (rad: number) => {
      const a = Array.from({ length: 121 }, (_, k) => (2 * Math.PI * k) / 120)
      return { x: a.map((v) => query[0] + rad * Math.cos(v)), y: a.map((v) => query[1] + rad * Math.sin(v)) }
    },
    [query],
  )
  const build = useCallback(
    (fig: Figure) => {
      const rings = shells.slice(0, step + 1).map((l) => circle(l.outer))
      const layers: Layer[] = [
        points([
          { name: 'data', x: X.map((p) => p[0]), y: X.map((p) => p[1]), colour: t.muted, size: 4, opacity: 0.6 },
        ]),
      ]
      if (rings.length > 0)
        layers.push(
          lines([
            {
              name: 'shells',
              x: rings.flatMap((r) => [...r.x, Number.NaN]),
              y: rings.flatMap((r) => [...r.y, Number.NaN]),
              colour: t.muted,
              width: 1,
            },
          ]),
        )
      if (last) layers.push(points(byClass(t, last.samples, last.classes, 4)))
      layers.push(points([{ name: 'query x', x: [query[0]], y: [query[1]], colour: t.fg, size: 13 }]))
      if (finalStep && result?.enemy)
        layers.push(
          points([
            { name: 'enemy', x: [result.enemy[0]], y: [result.enemy[1]], colour: t.fg, size: 12, symbol: 'cross' },
          ]),
        )
      if (finalStep && result?.enemy)
        layers.push(
          points([
            {
              name: 'sparse enemy',
              x: [result.sparse[0]],
              y: [result.sparse[1]],
              colour: t.fg,
              size: 12,
              symbol: 'diamond',
            },
          ]),
        )
      return cartesian(layers, { figure: fig, ...planeAxes })
    },
    [shells, step, circle, X, last, query, finalStep, result, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Growing Spheres: shells until an enemy"
      purpose="Growing Spheres samples uniformly in a ball around x, halving it while it already holds points of the other class, then in ever larger spherical shells until one does; the nearest such enemy, with its smallest changes undone while the class stays changed, is the counterfactual."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · search" columns={2}>
            <NumberField
              label="first radius η"
              value={radius}
              onChange={(v) => set({ radius: v })}
              min={0.1}
              max={3}
              step={0.05}
            />
            <NumberField
              label="samples per shell"
              value={samples}
              onChange={(v) => set({ samples: v })}
              min={20}
              max={5000}
              step={20}
              integer
              ladder={[100, 300, 1000]}
            />
          </ControlPanel>
          <div className="w-full">
            <Player controller={pb} stamp={(p) => `shell ${p + 1} of ${shells.length}`} />
          </div>
        </div>
      }
      readouts={[
        { label: 'shells', value: shells.length },
        { label: 'model evaluations', value: result ? result.evaluations : '—' },
        { label: 'this shell', value: last ? `${fmt(last.inner, 2)} < r ≤ ${fmt(last.outer, 2)}` : '—' },
        { label: 'enemies in it', value: last ? last.enemies : '—' },
        { label: 'enemy', value: result?.enemy ? `(${fmt(result.enemy[0])}, ${fmt(result.enemy[1])})` : '—' },
        { label: 'sparse enemy', value: result?.enemy ? `(${fmt(result.sparse[0])}, ${fmt(result.sparse[1])})` : '—' },
      ]}
      caption={`Uses the model and the query pinned above (train it there first); the immutable switches above apply here too. Each shell's outer circle is drawn up to the shell the player shows, with that shell's ${samples} samples coloured by the model's class; the first rounds halve the ball while it still holds enemies (none here unless x sits near the boundary), then shells of width η grow until one holds an enemy. The ink cross is the nearest enemy and the diamond its sparse version, which resets a feature to x's value whenever the class stays changed. Like Wachter's search, it ignores where the data (grey) lie: its enemy sits just past the boundary, often in empty space.`}
    >
      <ResponsiveChart aspect={1.3} build={build} />
    </FigureFrame>
  )
}

import { useCallback, useEffect, useMemo } from 'react'
import { generate } from 'omai-engine/data'
import { circles, moons } from 'omai-engine/datasets'
import { keyFromPath, uniform } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, contours, heatmap, lines, points, type PointSet } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure } from 'omai-render/figure'
import { tex } from 'omai-render/maths'
import {
  Equation,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  Toggle,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { divergingRamp, interpolateColours } from 'omai-render/theme'
import { useHeldRange } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'
import { predict, splineVmFit, splineVmProblem } from './fit'

const f3 = (v: number) => (Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : String(v))
const CELLS = 72

type Labelled = { rows: number[][]; ys: number[] }

/** omai-engine's generators as rows and 0/1 labels. */
const fromGenerated = (g: { data: { x: unknown; y?: unknown } }): Labelled => ({
  rows: toArray(g.data.x as Parameters<typeof toArray>[0]) as number[][],
  ys: Array.from(toFlat(g.data.y as Parameters<typeof toFlat>[0]), (v) => (v > 0.5 ? 1 : 0)),
})

const DATASETS = {
  moons: {
    label: 'two moons',
    make: (seed: number, n: number, noise: number): Labelled =>
      fromGenerated(generate(moons, { knobs: { n, noise, spacing: 'random' }, key: keyFromPath(0, 'svm2', seed) })),
  },
  xor: {
    label: 'XOR (uniform)',
    // Uniform on the square [−1, 1]², labelled 1 where the two coordinates have opposite signs.
    make: (seed: number, n: number): Labelled => {
      const rows = toArray(uniform(keyFromPath(0, 'svm2', seed), [n, 2], { low: -1, high: 1 })) as number[][]
      return { rows, ys: rows.map(([a = 0, b = 0]) => (a > 0 !== b > 0 ? 1 : 0)) }
    },
  },
  circles: {
    label: 'circles',
    make: (seed: number, n: number, noise: number): Labelled =>
      fromGenerated(
        generate(circles, { knobs: { n, noise: noise / 2, factor: 0.5 }, key: keyFromPath(0, 'svm2', seed) }),
      ),
  },
}
type DatasetKey = keyof typeof DATASETS
const DATASET_OPTIONS = (Object.keys(DATASETS) as DatasetKey[]).map((k) => ({ value: k, label: DATASETS[k].label }))
const DEGREES = [
  { value: 1, label: '1 (linear)' },
  { value: 2, label: '2 (quadratic)' },
  { value: 3, label: '3 (cubic)' },
]

export function SplineVm2dShowcase() {
  const t = useTokens()
  const { values, set } = useParams({
    dataset: 'moons' as DatasetKey,
    n: 300,
    noise: 0.15,
    seed: 1,
    degree: 3 as number,
    candidates: 6,
    interactions: true as boolean,
    penalty: 0,
    moveKnots: true as boolean,
    iterations: 400,
  })
  const { dataset: key, n, noise, seed, degree, candidates, interactions, penalty, moveKnots } = values
  const maxIter = values.iterations

  const data = useMemo(() => {
    const d = DATASETS[key].make(seed, n, noise)
    const pad = (k: number) => {
      const v = d.rows.map((r) => r[k] ?? 0)
      const lo = Math.min(...v)
      const hi = Math.max(...v)
      return [lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)] as [number, number]
    }
    return { rows: d.rows, ys: d.ys, rx: pad(0), ry: pad(1) }
  }, [key, n, noise, seed])

  // ── The fit: every iteration, computed once per setting ──
  const problem = useMemo(() => splineVmProblem(data.rows, data.ys, degree, 'bernoulli'), [data, degree])
  const states = useMemo(
    () => splineVmFit(problem, { candidates, interactions, moveKnots, penalty, maxIter, tolerance: 1e-3, window: 20 }),
    [problem, candidates, interactions, moveKnots, penalty, maxIter],
  )
  const runKey = JSON.stringify([key, n, noise, seed, degree, candidates, interactions, moveKnots, penalty, maxIter])
  // Every new run opens on its last iteration.
  const playback = usePlayback(states.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(states.length - 1)
  }, [states, pause, seek])
  const pos = Math.min(playback.frame, states.length - 1)
  const s = states[pos]!
  const toX = useMemo(() => (d: number, u: number) => (problem.lo[d] ?? 0) + u * (problem.span[d] ?? 1), [problem])

  // ── The surface: the moderated P(y = 1) on a grid, and the training accuracy ──
  const grid = useMemo(() => {
    const gx = Array.from({ length: CELLS }, (_, j) => data.rx[0] + ((j + 0.5) * (data.rx[1] - data.rx[0])) / CELLS)
    const gy = Array.from({ length: CELLS }, (_, i) => data.ry[0] + ((i + 0.5) * (data.ry[1] - data.ry[0])) / CELLS)
    return { gx, gy, points: gy.flatMap((y) => gx.map((x) => [x, y])) }
  }, [data])
  const surface = useMemo(() => {
    const prob = predict(problem, s, grid.points, false).probability
    const z = grid.gy.map((_, i) => Array.from(prob.subarray(i * CELLS, (i + 1) * CELLS)))
    const atData = predict(problem, s, data.rows, false).probability
    const accuracy = data.ys.filter((y, i) => ((atData[i] ?? 0) > 0.5 ? 1 : 0) === y).length / data.ys.length
    return { z, accuracy }
  }, [problem, s, grid, data])

  // ── Knots: lines for one-axis knots, dots for corners, both coloured by weight ──
  const wFull = useMemo(() => {
    const all = states.flatMap((st) => st.weights.map(Math.abs)).sort((a, b) => a - b)
    return all.length ? Math.max(all[Math.floor(0.95 * (all.length - 1))] ?? 0, 1e-12) : 1
  }, [states])
  // Diverging: blue negative, red positive (rdbu reversed), on a square-root scale, full at |w| = wFull.
  const colourOf = useMemo(() => {
    const ramp = [...divergingRamp('rdbu')].reverse()
    return (w: number) =>
      interpolateColours(ramp, 0.5 + 0.5 * Math.sign(w) * Math.sqrt(Math.min(1, Math.abs(w) / wFull)))
  }, [wFull])
  const knots = useMemo(() => {
    const lx: number[] = []
    const ly: number[] = []
    const edge: PointSet[] = []
    const corners: PointSet[] = []
    s.terms.forEach((term, j) => {
      const colour = colourOf(s.weights[j] ?? 0)
      if (term.dims.length === 2) {
        corners.push({
          name: 'corner weight',
          x: [toX(0, term.at[0] ?? 0)],
          y: [toX(1, term.at[1] ?? 0)],
          colour,
          size: 12,
          symbol: 'diamond',
        })
      } else if (term.dims[0] === 0) {
        const x = toX(0, term.at[0] ?? 0)
        lx.push(x, x, Number.NaN)
        ly.push(data.ry[0], data.ry[1], Number.NaN)
        edge.push({ name: 'axis knot weight', x: [x], y: [data.ry[0]], colour, size: 11 })
      } else {
        const y = toX(1, term.at[0] ?? 0)
        lx.push(data.rx[0], data.rx[1], Number.NaN)
        ly.push(y, y, Number.NaN)
        edge.push({ name: 'axis knot weight', x: [data.rx[0]], y: [y], colour, size: 11 })
      }
    })
    return { lx, ly, edge, corners }
  }, [s, data, toX, colourOf])
  const series = useMemo(
    () => ({
      x: states.map((_, i) => i),
      objective: states.map((st) => st.objective),
      main: states.map((st) => st.terms.filter((term) => term.dims.length === 1).length),
      corners: states.map((st) => st.terms.filter((term) => term.dims.length === 2).length),
    }),
    [states],
  )
  const nMain = s.terms.filter((term) => term.dims.length === 1).length
  const nCorner = s.terms.length - nMain
  const evRange = useHeldRange(
    niceRange(padRange(extentOf(series.objective.filter(Number.isFinite)) ?? [0, 1], 0.04)),
    runKey,
  )

  const surfaceLayer = useMemo(
    () =>
      heatmap(surface.z, { x: grid.gx, y: grid.gy, ramp: 'blues', range: [0, 1], label: 'P(y = 1)', opacity: 0.85 }),
    [surface, grid],
  )
  const buildSurface = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surfaceLayer,
          contours(surface.z, { x: grid.gx, y: grid.gy, levels: [0.5], colour: t.fg, labels: false, width: 1.5 }),
          points(
            [0, 1].map((c) => ({
              name: `y = ${c}`,
              x: data.rows.filter((_, i) => data.ys[i] === c).map((r) => r[0] ?? 0),
              y: data.rows.filter((_, i) => data.ys[i] === c).map((r) => r[1] ?? 0),
              colour: c === 1 ? t.tab1 : t.tab0,
              size: 4,
              opacity: 0.7,
              symbol: c === 1 ? 'rect' : 'circle',
            })),
          ),
          ...(knots.lx.length > 0
            ? [lines([{ name: 'axis knots', x: knots.lx, y: knots.ly, colour: t.fg, dash: 'dashed', width: 1 }])]
            : []),
          ...(knots.edge.length > 0 ? [points(knots.edge)] : []),
          ...(knots.corners.length > 0 ? [points(knots.corners)] : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: data.rx },
          y: { label: 'x₂', limits: data.ry },
        },
      ),
    [surfaceLayer, surface, grid, data, knots, t],
  )
  const buildEvidence = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: penalty > 0 ? 'objective' : 'log evidence', x: series.x, y: series.objective, colour: t.tab0 },
          ]),
          points([{ name: 'shown', x: [pos], y: [series.objective[pos] ?? 0], colour: t.fg, size: 8 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'iteration', limits: [0, Math.max(1, states.length - 1)] },
          y: { label: `log p(y | α, t)${penalty > 0 ? ' − λK' : ''}`, limits: evRange },
        },
      ),
    [series, pos, penalty, states.length, evRange, t],
  )
  const buildCounts = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'axis knots', x: series.x, y: series.main, colour: t.tab1 },
            { name: 'corner terms', x: series.x, y: series.corners, colour: t.tab2 },
          ]),
          points([
            {
              name: 'shown',
              x: [pos, pos],
              y: [series.main[pos] ?? 0, series.corners[pos] ?? 0],
              colour: t.fg,
              size: 8,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'iteration', limits: [0, Math.max(1, states.length - 1)] },
          y: { label: 'terms', limits: [0, Math.max(1, ...series.main, ...series.corners)] },
        },
      ),
    [series, pos, states.length, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="SplineVM in two dimensions: the prediction surface"
      purpose="The same sparse Bayesian spline on two inputs: knots on each axis and corner terms (products of a knot on each axis), selected by the evidence and moved by its gradient. The surface is the predicted class probability."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select label="1 · data" value={key} options={DATASET_OPTIONS} onChange={(v) => set({ dataset: v })} />
            <NumberField label="n" value={n} onChange={(v) => set({ n: v })} min={40} max={800} step={1} integer />
            <NumberField
              label="noise sd (not XOR)"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0.01}
              max={0.5}
              step={0.01}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={999}
              step={1}
              integer
            />
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <Select label="2 · degree p" value={degree} options={DEGREES} onChange={(v) => set({ degree: v })} />
            <NumberField
              label="candidate knots per axis"
              value={candidates}
              onChange={(v) => set({ candidates: v })}
              min={2}
              max={12}
              step={1}
              integer
            />
            <Toggle label="corner terms" value={interactions} onChange={(v) => set({ interactions: v })} />
            <NumberField
              label="knot cost λ (nats)"
              value={penalty}
              onChange={(v) => set({ penalty: v })}
              min={0}
              max={20}
              step={0.1}
              ladder={[0, 1, 2, 3, 5]}
            />
            <Toggle label="move knots" value={moveKnots} onChange={(v) => set({ moveKnots: v })} />
            <NumberField
              label="iterations (at most)"
              value={maxIter}
              onChange={(v) => set({ iterations: v })}
              min={10}
              max={5000}
              step={1}
              integer
              ladder={[100, 400, 1000, 3000]}
            />
          </div>
          <Player
            controller={playback}
            stamp={(p) => {
              const st = states[p]
              if (!st) return `iteration ${p}`
              const removed = st.pruned.length ? `, ${st.pruned.length} removed` : ''
              return `iteration ${p}: ${st.terms.length} terms${removed}${st.converged ? ' (converged)' : ''}`
            }}
          />
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'axis knots', value: nMain },
        { label: 'corner terms', value: nCorner },
        { label: 'log evidence (Laplace)', value: f3(s.logEvidence) },
        ...(penalty > 0 ? [{ label: 'objective (− λ per term)', value: f3(s.objective) }] : []),
        { label: 'training accuracy', value: f3(surface.accuracy) },
        { label: '|w| at full colour', value: f3(wFull) },
        { label: 'iterations', value: `${states.length - 1}${states.at(-1)?.converged ? ' (converged)' : ''}` },
      ]}
      caption={`${n} labelled points (omai ${key === 'moons' ? 'moons' : key === 'xor' ? 'uniform draws labelled by XOR' : 'circles'}). Each input is rescaled to [0, 1]. The latent function f has a tensor polynomial part (every u₁^a u₂^b with a, b ≤ ${degree}) with a fixed prior, a truncated power per axis knot (a ridge: the ${degree === 1 ? 'slope' : 'p-th derivative'} along that axis jumps at the knot, everywhere along the other axis)${interactions ? ', and a corner term per pair of knots, (u₁ − a)₊^p (u₂ − b)₊^p, which is non-zero only in the quadrant above and to the right of its corner (as in MARS)' : ''}. Each term weight has its own ARD precision. The fit starts from ${candidates} candidate knots per axis${interactions ? ` and the ${candidates * candidates} corners they make` : ''}, and repeats: the best αⱼ for every term given the others (Tipping and Faul's sⱼ, qⱼ from the Laplace approximation; a term is removed when keeping it gains no more than λ = ${penalty} nats of evidence), then ${moveKnots ? 'one gradient step on every knot location and corner' : 'nothing more (knot moves are off)'}. The run stops after ${maxIter} iterations or once 20 iterations together gain under 10⁻³ nats. Left: the predicted P(y = 1) (moderated by the uncertainty in f) with its 0.5 contour, the data by class, axis knots as dashed lines with a dot at the edge, and corner terms as diamonds, each dot coloured by its weight (diverging: red positive, blue negative; square-root scale, full at the readout’s |w|). Right: the log evidence${penalty > 0 ? ' minus λ per term' : ''} and the numbers of axis knots and corner terms per iteration. Prototype: local numerics in the lab, not yet in the engine.`}
    >
      <div className="flex flex-col gap-2">
        <Equation>
          {tex`P(y = 1) = \sigma\Big(\sum_{e} c_e u_1^{e_1} u_2^{e_2} + \sum_{j} w_j\,(u_{d_j} - t_j)_+^{p} + \sum_{k} v_k\,(u_1 - a_k)_+^{p}\,(u_2 - b_k)_+^{p}\Big)`}
        </Equation>
        <div className="grid grid-cols-1 gap-2 md:grid-cols-[8fr_5fr]">
          <ResponsiveChart aspect={(data.rx[1] - data.rx[0]) / (data.ry[1] - data.ry[0])} build={buildSurface} />
          <div className="flex flex-col gap-1">
            <ResponsiveChart aspect={1.6} build={buildEvidence} />
            <ResponsiveChart aspect={1.6} build={buildCounts} />
          </div>
        </div>
      </div>
    </FigureFrame>
  )
}

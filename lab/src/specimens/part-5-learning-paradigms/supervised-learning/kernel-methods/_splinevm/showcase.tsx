import { useCallback, useEffect, useMemo, type ReactNode } from 'react'
import { curve } from 'omai-engine/datasets'
import { keyFromPath, uniform } from 'omai-engine/random'
import { tensor, toFlat } from 'omai-engine/tensor'
import { band as bandLayer, cartesian, lines, points, rug, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { tex } from 'omai-render/maths'
import {
  ControlPanel,
  Equation,
  FigureFrame,
  NumberField,
  Player,
  Readouts,
  ResponsiveChart,
  Select,
  Toggle,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { divergingRamp, interpolateColours } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'
import { band, f3 } from '../_gaussian-processes/incremental'
import { CLASS_RANGE, CLASSIFICATION, REGRESSION, sigmoid } from './data'
import { predict, splineVmFit, splineVmProblem, type Likelihood, type SplineVmState } from './fit'

const GRID = 301
/** Shades of the diverging scale the knot dots are drawn in (one points set per shade). */
const SHADES = 21

/** The named curves of REGRESSION (aifn's regression1d functions), as functions of one number. */
const NAMED: Record<string, (x: number) => number> = {
  step: (x) => (x < 0 ? -1 : 1),
  sinc: (x) => (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x)),
  bump: (x) => Math.exp(-8 * x * x),
  doppler: (x) => Math.sqrt(x * (1 - x)) * Math.sin((2.1 * Math.PI) / (x + 0.05)),
}

const DEGREES = [
  { value: 1, label: '1 (linear)' },
  { value: 2, label: '2 (quadratic)' },
  { value: 3, label: '3 (cubic)' },
]

type ModelParams = { degree: number; candidates: number; penalty: number; moveKnots: boolean }
const MODEL_DEFAULTS: ModelParams = { degree: 3, candidates: 30, penalty: 0, moveKnots: true }

/** The spline row of controls, shared by both figures. */
function ModelControls(props: { model: ModelParams; set: (patch: Partial<ModelParams>) => void }) {
  const { model, set } = props
  return (
    <ControlPanel title="2 · spline" columns={4}>
      <Select label="degree p" value={model.degree} options={DEGREES} onChange={(v) => set({ degree: v })} />
      <NumberField
        label="candidate knots"
        value={model.candidates}
        onChange={(v) => set({ candidates: v })}
        min={3}
        max={100}
        step={1}
        integer
      />
      <NumberField
        label="knot cost λ (nats)"
        value={model.penalty}
        onChange={(v) => set({ penalty: v })}
        min={0}
        max={20}
        step={0.1}
        ladder={[0, 1, 2, 3, 5]}
      />
      <Toggle label="move knots" value={model.moveKnots} onChange={(v) => set({ moveKnots: v })} />
    </ControlPanel>
  )
}

// ── Regression ──

type RegressionKey = keyof typeof REGRESSION
const REGRESSION_OPTIONS = (Object.keys(REGRESSION) as RegressionKey[]).map((k) => ({
  value: k,
  label: REGRESSION[k].label,
}))

export function SplineVmShowcase() {
  const { values: p, set } = useParams({
    dataset: 'step' as RegressionKey,
    n: 150,
    noise: 0.1,
    seed: 1,
    ...MODEL_DEFAULTS,
  })
  const { n, noise, seed } = p
  const key = p.dataset
  const spec = REGRESSION[key]
  const data = useMemo(() => {
    const f = typeof spec.fn === 'string' ? (NAMED[spec.fn] ?? ((x: number) => x)) : spec.fn
    const d = curve(keyFromPath(0, 'lab/splinevm', seed), {
      fn: (x) => tensor(Array.from(toFlat(x), f)),
      range: [spec.range[0], spec.range[1]],
      design: 'sorted',
      n,
      noise,
    }).data
    const gridX = Array.from(
      { length: GRID },
      (_, i) => spec.range[0] + ((spec.range[1] - spec.range[0]) * i) / (GRID - 1),
    )
    return { xs: Array.from(toFlat(d.x)), ys: Array.from(toFlat(d.y)), gridX, truth: gridX.map(f) }
  }, [n, noise, seed, spec])
  return (
    <SplineVmView
      likelihood="gaussian"
      model={p}
      setModel={set}
      dataControls={
        <ControlPanel title="1 · data" columns={4}>
          <Select label="data" value={key} options={REGRESSION_OPTIONS} onChange={(v) => set({ dataset: v })} />
          <NumberField label="n" value={n} onChange={(v) => set({ n: v })} min={20} max={400} step={1} integer />
          <NumberField
            label="noise sd"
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
        </ControlPanel>
      }
      data={data}
      range={spec.range}
      runKey={JSON.stringify([key, n, noise, seed])}
      title="SplineVM: spline knots chosen and placed by the evidence"
      intro={`${n} noisy observations (omai-engine’s curve), y = f(x) + ε.`}
    />
  )
}

// ── Classification ──

type ClassificationKey = keyof typeof CLASSIFICATION
const CLASSIFICATION_OPTIONS = (Object.keys(CLASSIFICATION) as ClassificationKey[]).map((k) => ({
  value: k,
  label: CLASSIFICATION[k].label,
}))

export function SplineVmClassificationShowcase() {
  const { values: p, set } = useParams({
    dataset: 'window' as ClassificationKey,
    n: 300,
    seed: 1,
    iterations: 400,
    ...MODEL_DEFAULTS,
  })
  const { n, seed } = p
  const key = p.dataset
  const prob = CLASSIFICATION[key].p
  const data = useMemo(() => {
    // x uniform on the range (sorted), a label y ~ Bernoulli(p(x)), and a small vertical jitter for drawing.
    const u = Array.from(uniform(keyFromPath(0, 'lab/splinevm-class', seed), [3 * n]).data)
    const [a, b] = CLASS_RANGE
    const xs = u.slice(0, n).map((v) => a + (b - a) * v)
    xs.sort((s, t) => s - t)
    const ys = xs.map((x, i) => (u[n + i] < prob(x) ? 1 : 0))
    const gridX = Array.from({ length: GRID }, (_, i) => a + ((b - a) * i) / (GRID - 1))
    return { xs, ys, shown: ys.map((y, i) => y + 0.08 * (u[2 * n + i] - 0.5)), gridX, truth: gridX.map(prob) }
  }, [n, seed, prob])
  return (
    <SplineVmView
      likelihood="bernoulli"
      model={p}
      setModel={set}
      dataControls={
        <>
          <ControlPanel title="1 · data" columns={3}>
            <Select
              label="P(y = 1 | x)"
              value={key}
              options={CLASSIFICATION_OPTIONS}
              onChange={(v) => set({ dataset: v })}
            />
            <NumberField label="n" value={n} onChange={(v) => set({ n: v })} min={20} max={800} step={1} integer />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={999}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="fit">
            <NumberField
              label="iterations (at most)"
              value={p.iterations}
              onChange={(v) => set({ iterations: v })}
              min={10}
              max={5000}
              step={1}
              integer
              ladder={[100, 400, 1000, 3000]}
            />
          </ControlPanel>
        </>
      }
      data={data}
      range={CLASS_RANGE}
      runKey={JSON.stringify([key, n, seed])}
      maxIter={p.iterations}
      title="SplineVM classification: knots where the class probability changes"
      intro={`${n} labels y ∈ {0, 1} drawn with P(y = 1 | x) = ${key === 'window' ? '0.9 inside |x| < 0.6 and 0.1 outside' : key === 'threshold' ? 'σ(12x)' : '0.5 + 0.4 sin(1.5πx)'}; the model is P(y = 1) = σ(f(x)), σ the logistic sigmoid.`}
    />
  )
}

// ── The shared view ──

type ViewData = { xs: number[]; ys: number[]; shown?: number[]; gridX: number[]; truth: number[] }

/** Points each drawn in its own colour, as one points set per colour under one legend name. */
function colouredPoints(
  name: string,
  xs: readonly number[],
  ys: readonly number[],
  colours: readonly string[],
  size: number,
): Layer[] {
  const by = new Map<string, { x: number[]; y: number[] }>()
  xs.forEach((x, i) => {
    const c = colours[i] ?? '#888888'
    const g = by.get(c) ?? { x: [], y: [] }
    g.x.push(x)
    g.y.push(ys[i])
    by.set(c, g)
  })
  if (by.size === 0) return []
  return [points([...by].map(([colour, g]) => ({ name, x: g.x, y: g.y, colour, size, opacity: 1 })))]
}

function SplineVmView(props: {
  likelihood: Likelihood
  model: ModelParams
  setModel: (patch: Partial<ModelParams>) => void
  dataControls: ReactNode
  data: ViewData
  range: readonly [number, number]
  runKey: string
  /** Iterations at most; the run also stops early once 20 iterations together gain under 10⁻³ nats. */
  maxIter?: number
  title: string
  intro: string
}) {
  const t = useTokens()
  const { likelihood, data, range } = props
  const gaussian = likelihood === 'gaussian'
  const { candidates, moveKnots, penalty } = props.model
  const maxIter = props.maxIter
  const degree = Number(props.model.degree)
  const { xs, ys, gridX, truth } = data

  // ── The fit: every iteration, computed once per setting (milliseconds) ──
  const problem = useMemo(() => splineVmProblem(xs, ys, degree, likelihood), [xs, ys, degree, likelihood])
  const states = useMemo(
    () =>
      splineVmFit(problem, {
        candidates,
        moveKnots,
        penalty,
        ...(maxIter === undefined ? {} : { maxIter, tolerance: 1e-3, window: 20 }),
      }),
    [problem, candidates, moveKnots, penalty, maxIter],
  )
  const runKey = JSON.stringify([props.runKey, degree, candidates, moveKnots, penalty, maxIter])
  // A new run opens at iteration 0.
  const playback = usePlayback(states.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [runKey, pause, seek])
  const pos = Math.min(playback.frame, states.length - 1)
  const s = states[pos]
  const toX = useMemo(() => (u: number) => problem.lo[0] + u * problem.span[0], [problem])

  // ── Colour: a knot's weight wⱼ on the diverging scale (square-root, so small weights still show), full colour at the
  // 95th percentile of |w| over the run, in SHADES steps ──
  const wFull = useMemo(() => {
    const all = states.flatMap((st) => st.weights.map(Math.abs)).sort((a, b) => a - b)
    return all.length ? Math.max(all[Math.floor(0.95 * (all.length - 1))], 1e-12) : 1
  }, [states])
  const colourOf = useMemo(() => {
    const ramp = divergingRamp('rdbu')
    const shades = Array.from({ length: SHADES }, (_, i) => interpolateColours(ramp, i / (SHADES - 1)))
    return (w: number) => {
      const f = 0.5 + 0.5 * Math.sign(w) * Math.sqrt(Math.min(1, Math.abs(w) / wFull))
      return shades[Math.round(f * (SHADES - 1))]
    }
  }, [wFull])

  const view = useMemo(() => {
    const withNoise = predict(problem, s, gridX, true)
    const latent = predict(problem, s, gridX, false)
    const knotX = knotsOf(s).map(toX)
    const knotColours = s.weights.map(colourOf)
    if (gaussian) return { ...band(latent.mean, withNoise.variance), knotX, knotColours, accuracy: Number.NaN }
    // Classification: the moderated probability, and σ(f) at the latent mean ± 2 sd.
    const b = band(latent.mean, latent.variance)
    const atData = predict(problem, s, xs, false).probability
    const accuracy = ys.filter((y, i) => (atData[i] > 0.5 ? 1 : 0) === y).length / ys.length
    return {
      mean: Array.from(latent.probability),
      upper: b.upper.map(sigmoid),
      lower: b.lower.map(sigmoid),
      knotX,
      knotColours,
      accuracy,
    }
  }, [problem, s, gridX, toX, colourOf, gaussian, xs, ys])

  // ── Knot paths over the iterations: a coloured mark per knot per iteration, and where knots were removed ──
  const paths = useMemo(() => {
    const seg = { x: [] as number[], y: [] as number[] }
    const marks = { x: [] as number[], y: [] as number[], colours: [] as string[] }
    const removed = { x: [] as number[], y: [] as number[] }
    states.forEach((st, i) => {
      knotsOf(st).forEach((u, j) => {
        marks.x.push(toX(u))
        marks.y.push(i)
        marks.colours.push(colourOf(st.weights[j]))
      })
      if (i === 0) return
      const before = knotsOf(states[i - 1])
      const prev = new Map(states[i - 1].ids.map((id, j) => [id, before[j]]))
      const now = knotsOf(st)
      st.ids.forEach((id, j) => {
        const u0 = prev.get(id)
        if (u0 !== undefined) (seg.x.push(toX(u0), toX(now[j]), Number.NaN), seg.y.push(i - 1, i, Number.NaN))
      })
      for (const r of st.pruned) {
        removed.x.push(toX(r.at[0]))
        removed.y.push(i)
      }
    })
    return { seg, marks, removed, start: knotsOf(states[0]).map(toX) }
  }, [states, toX, colourOf])
  const series = useMemo(
    () => ({
      x: states.map((_, i) => i),
      objective: states.map((st) => st.objective),
      count: states.map((st) => st.terms.length),
    }),
    [states],
  )

  const yRange: [number, number] = useMemo(() => {
    if (!gaussian) return [-0.12, 1.12]
    const lo = Math.min(...ys)
    const hi = Math.max(...ys)
    return [lo - 0.25 * (hi - lo), hi + 0.25 * (hi - lo)]
  }, [ys, gaussian])
  const iterLimits = useMemo((): [number, number] => [0, Math.max(1, states.length - 1)], [states])
  const knotFoot = yRange[0] + 0.03 * (yRange[1] - yRange[0])
  const jump = degree === 1 ? 'slope' : degree === 2 ? 'second derivative' : 'third derivative'

  const buildTop = useCallback(
    (fig: Figure) => {
      const knotLines = { x: [] as number[], y: [] as number[] }
      for (const x of view.knotX)
        (knotLines.x.push(x, x, Number.NaN), knotLines.y.push(yRange[0], yRange[1], Number.NaN))
      const k = gaussian ? 0 : 2
      return cartesian(
        [
          bandLayer([
            {
              name: gaussian ? 'predictive ± 2 sd' : 'σ(f) at f ± 2 sd',
              x: gridX,
              lower: view.lower,
              upper: view.upper,
              colour: slot(t, k),
              opacity: 0.2,
            },
          ]),
          gaussian
            ? points([{ name: 'data', x: xs, y: ys, colour: t.muted, size: 4, opacity: 0.6 }])
            : points([
                {
                  x: xs,
                  y: data.shown ?? ys,
                  groups: ys,
                  groupNames: { '0': 'y = 0', '1': 'y = 1' },
                  size: 4,
                  opacity: 0.6,
                },
              ]),
          lines([
            {
              name: gaussian ? 'truth' : 'true P(y = 1 | x)',
              x: gridX,
              y: truth,
              colour: t.fg,
              dash: 'dashed',
              width: 1.5,
            },
            { name: gaussian ? 'predictive mean' : 'predicted P(y = 1)', x: gridX, y: view.mean, colour: slot(t, k) },
            ...(knotLines.x.length
              ? [{ name: 'knots', ...knotLines, colour: t.muted, dash: 'dashed' as const, width: 1 }]
              : []),
          ]),
          ...colouredPoints(
            'knot weight',
            view.knotX,
            view.knotX.map(() => knotFoot),
            view.knotColours,
            11,
          ),
          rug(paths.start, { name: 'starting candidates', colour: t.muted }),
        ],
        {
          figure: fig,
          x: { label: 'x', limits: [range[0], range[1]] },
          y: { label: gaussian ? 'y' : 'P(y = 1)', limits: yRange },
        },
      )
    },
    [t, view, yRange, gaussian, gridX, xs, ys, data.shown, truth, knotFoot, paths, range],
  )
  const evLabel = `${gaussian ? 'log p(y | α, β, t)' : 'log p(y | α, t) (Laplace)'}${penalty > 0 ? ' − λK' : ''}`
  const buildEvidence = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: penalty > 0 ? 'objective' : 'log evidence', x: series.x, y: series.objective, colour: slot(t, 0) },
          ]),
          points([{ name: 'shown', x: [pos], y: [series.objective[pos]], colour: t.fg, size: 9 }]),
        ],
        { figure: fig, legend: false, x: { label: 'iteration', limits: iterLimits }, y: { label: evLabel } },
      ),
    [t, series, pos, penalty, evLabel, iterLimits],
  )
  const buildCount = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'knots', x: series.x, y: series.count, colour: slot(t, 1) }]),
          points([{ name: 'shown', x: [pos], y: [series.count[pos]], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'iteration', limits: iterLimits },
          y: { label: 'knots', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [t, series, pos, iterLimits],
  )
  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'knot paths', ...paths.seg, colour: t.muted, width: 1 }]),
          ...colouredPoints('weight', paths.marks.x, paths.marks.y, paths.marks.colours, 6),
          ...(paths.removed.x.length > 0
            ? [
                points([
                  {
                    name: 'removed',
                    x: paths.removed.x,
                    y: paths.removed.y,
                    colour: slot(t, 2),
                    symbol: 'cross',
                    size: 8,
                  },
                ]),
              ]
            : []),
          ...colouredPoints(
            'knots now',
            view.knotX,
            view.knotX.map(() => pos),
            view.knotColours,
            11,
          ),
        ],
        {
          figure: fig,
          x: { label: 'x', limits: [range[0], range[1]] },
          y: { label: 'iteration', limits: iterLimits },
        },
      ),
    [t, paths, view, pos, range, iterLimits],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={props.title}
      purpose="A degree-p spline in truncated-power form gives each knot a weight, the jump in the p-th derivative there. An ARD prior on those weights lets the evidence switch knots off, and its gradient moves the survivors to where the curve bends."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          {props.dataControls}
          <ModelControls model={props.model} set={props.setModel} />
          <ControlPanel title="3 · play">
            <Player
              controller={playback}
              stamp={(q) => {
                const st = states[q]
                if (!st) return `iteration ${q}`
                const removed = st.pruned.length ? `, ${st.pruned.length} removed` : ''
                return `iteration ${q}: ${st.terms.length} knots${removed}${st.converged ? ' (converged)' : ''}`
              }}
            />
          </ControlPanel>
        </div>
      }
      caption={`${props.intro} The latent function f is a degree-${degree} spline in u (x rescaled to [0, 1]): a polynomial with a vague prior, plus one truncated power (u − tⱼ)₊ raised to the power ${degree} per knot, whose weight wⱼ is the jump in the ${jump} of f at tⱼ. Each wⱼ has its own precision αⱼ (automatic relevance determination, as in the relevance vector machine). The fit starts from ${candidates} evenly spaced candidate knots and repeats: set every αⱼ to its best value given the others, αⱼ = sⱼ²/(qⱼ² − sⱼ) with sⱼ, qⱼ the sparsity and quality factors of Tipping and Faul's fast RVM (a knot with qⱼ² ≤ sⱼ gets αⱼ = ∞ and is removed)${gaussian ? ', re-estimate the noise precision β' : ''}, and ${moveKnots ? 'take one step tⱼ ← tⱼ + η ∂ln p(y)/∂tⱼ on the knot locations' : 'keep the knots where they started (knot moves are off)'}.${gaussian ? ' Each move raises the evidence.' : ' The posterior is the Laplace approximation at the mode of f (Newton’s method), so the evidence is approximate and can dip by a little between iterations.'} Top: ${gaussian ? 'the predictive mean ± 2 sd with noise (blue), the truth (ink, dashed)' : 'the predicted P(y = 1), moderated by the uncertainty in f (green), with σ(f) at f ± 2 sd shaded, the true P(y = 1 | x) (ink, dashed), and the labels, jittered'}, and the knots at this iteration (dashed lines, with a dot coloured by the knot’s weight wⱼ on the diverging scale: red for wⱼ > 0, where the ${jump} of f increases, blue for wⱼ < 0, pale near 0; square-root scale, full colour at the readout’s |w|). Bottom left: the log evidence${penalty > 0 ? ` minus λ = ${penalty} nats per knot (a prior p(K) ∝ e^(−λK) on the knot count K; λ = 0 leaves the sparsity to the evidence's own Occam factor, and λ = ½ ln N = ${(0.5 * Math.log(xs.length)).toFixed(2)} would be BIC's price)` : ''} and the knot count per iteration. Bottom right: each knot’s path over the iterations, coloured by its weight at each iteration (crosses: removed). Prototype: local numerics in the lab, not yet in the engine.`}
    >
      <div className="flex flex-col gap-3">
        <Equation>
          {gaussian
            ? tex`y = f(u) + \varepsilon, \quad f(u) = \sum_{k=0}^{p} c_k u^k + \sum_{j} w_j\,(u - t_j)_+^{p}, \quad w_j \sim \mathcal N(0, \alpha_j^{-1})`
            : tex`P(y = 1) = \sigma\big(f(u)\big), \quad f(u) = \sum_{k=0}^{p} c_k u^k + \sum_{j} w_j\,(u - t_j)_+^{p}, \quad w_j \sim \mathcal N(0, \alpha_j^{-1})`}
        </Equation>
        <ResponsiveChart aspect={720 / 300} narrowAspect={1.3} build={buildTop} />
        <div className="grid grid-cols-1 gap-2 md:grid-cols-[1.1fr_1fr]">
          <div className="flex flex-col gap-1">
            <ResponsiveChart aspect={380 / 130} narrowAspect={2} build={buildEvidence} />
            <ResponsiveChart aspect={380 / 130} narrowAspect={2} build={buildCount} />
          </div>
          <ResponsiveChart aspect={340 / 260} build={buildPaths} />
        </div>
        <div className="flex flex-col gap-1">
          <div className="text-xs font-medium text-muted-foreground">at this iteration</div>
          <Readouts
            items={[
              { label: 'knots', value: String(s.terms.length) },
              { label: 'log evidence', value: f3(s.logEvidence) },
              ...(penalty > 0 ? [{ label: 'objective (− λ per knot)', value: f3(s.objective) }] : []),
              gaussian
                ? { label: 'σ = 1/√β', value: f3(1 / Math.sqrt(s.beta)) }
                : { label: 'training accuracy', value: f3(view.accuracy) },
              { label: 'largest knot move (x)', value: f3(s.moved * problem.span[0]) },
              { label: '|w| at full colour', value: f3(wFull) },
              { label: 'iterations', value: `${states.length - 1}${states.at(-1)?.converged ? ' (converged)' : ''}` },
            ]}
          />
        </div>
      </div>
    </FigureFrame>
  )
}

/** The knot locations of a 1-D fit's terms (u units). */
const knotsOf = (st: SplineVmState) => st.terms.map((term) => term.at[0])

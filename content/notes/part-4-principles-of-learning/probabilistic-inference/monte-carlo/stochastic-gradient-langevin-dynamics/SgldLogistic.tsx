import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { splitRhat } from '../../_shared/mcmc'

/** Bayesian logistic regression without intercept: y ~ Bern(σ(wᵀx)), w ~ N(0, τ²I), N = 50 points. */
const N = 50
const TAU = 2
const TRUE_W: [number, number] = [1.5, -1]
/** Points drawn per burn-in path, and kept samples drawn in all; the readouts use every sample. */
const BURN_POINTS = 400
const SHOWN = 3000
/** Player frames. Steps taken grow with the square of the frame, so the burn-in from the start plays slowly. */
const FRAMES = 241
const stepsAt = (f: number, n: number) => Math.round(n * (f / (FRAMES - 1)) ** 2)

const DATA = (() => {
  const g = new Generator(3)
  return Array.from({ length: N }, () => {
    const x: [number, number] = [item(g.normal([])), item(g.normal([]))]
    const p = 1 / (1 + Math.exp(-(TRUE_W[0] * x[0] + TRUE_W[1] * x[1])))
    return { x, y: item(g.uniform([])) < p ? 1 : 0 }
  })
})()

const softplus = (z: number) => (z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z)))

function logPosterior(w0: number, w1: number) {
  let s = -(w0 * w0 + w1 * w1) / (2 * TAU * TAU)
  for (const { x, y } of DATA) {
    const z = w0 * x[0] + w1 * x[1]
    s += y * z - softplus(z)
  }
  return s
}

const W0 = toFlat(linspace(-0.5, 5.5, 61))
const W1 = toFlat(linspace(-3.5, 1.5, 61))

/** Exact posterior on the grid, normalised to sum to 1, with its mean and marginal standard deviations. */
const EXACT = (() => {
  const logs = W1.map((b) => W0.map((a) => logPosterior(a, b)))
  const top = Math.max(...logs.flat())
  const z = logs.map((row) => row.map((l) => Math.exp(l - top)))
  const total = z.flat().reduce((s, v) => s + v, 0)
  let m0 = 0
  let m1 = 0
  W1.forEach((b, i) => W0.forEach((a, j) => ((m0 += (a * z[i][j]) / total), (m1 += (b * z[i][j]) / total))))
  let v0 = 0
  W1.forEach((_, i) => W0.forEach((a, j) => (v0 += ((a - m0) ** 2 * z[i][j]) / total)))
  return { z, mean: [m0, m1], sd0: Math.sqrt(v0) }
})()

const BATCH_OPTIONS = [
  { value: '1', label: '1' },
  { value: '5', label: '5' },
  { value: '10', label: '10' },
  { value: '50', label: '50 (full)' },
] as const
type Batch = (typeof BATCH_OPTIONS)[number]['value']

/** Per-example gradient of log p(y | x, w). */
function exampleGrad(w: [number, number], i: number): [number, number] {
  const { x, y } = DATA[i]
  const r = y - 1 / (1 + Math.exp(-(w[0] * x[0] + w[1] * x[1])))
  return [r * x[0], r * x[1]]
}

/**
 * SGLD (Welling & Teh 2011): w ← w + (ε_t/2)(∇log p(w) + (N/n) Σ_batch ∇log p(y_i | x_i, w)) + N(0, ε_t I), with
 * ε_t = a (1 + t/100)^(−γ). Without injected noise it is minibatch SGD on the negative log posterior.
 */
function sgld(
  a: number,
  gamma: number,
  n: number,
  steps: number,
  noise: boolean,
  start: [number, number],
  seed: number,
) {
  const g = new Generator(keyFromPath(0, seed))
  const w: [number, number] = [...start]
  const path = { x: [w[0]], y: [w[1]] }
  const order = Array.from({ length: N }, (_, i) => i)
  let eps = a
  for (let t = 0; t < steps; t++) {
    eps = a * (1 + t / 100) ** -gamma
    // Partial Fisher–Yates shuffle: the first n entries are a batch drawn without replacement.
    for (let i = 0; i < n; i++) {
      const j = i + Math.floor(item(g.uniform([])) * (N - i))
      ;[order[i], order[j]] = [order[j], order[i]]
    }
    let g0 = -w[0] / (TAU * TAU)
    let g1 = -w[1] / (TAU * TAU)
    for (let i = 0; i < n; i++) {
      const [d0, d1] = exampleGrad(w, order[i])
      g0 += (N / n) * d0
      g1 += (N / n) * d1
    }
    const sd = noise ? Math.sqrt(eps) : 0
    w[0] += (eps / 2) * g0 + sd * item(g.normal([]))
    w[1] += (eps / 2) * g1 + sd * item(g.normal([]))
    if (!Number.isFinite(w[0]) || Math.abs(w[0]) > 1e3 || Math.abs(w[1]) > 1e3) break
    path.x.push(w[0])
    path.y.push(w[1])
  }
  return { path, eps, end: w }
}

/**
 * Ratio of the trace of the minibatch-gradient noise covariance in one update, (ε²/4)(N²/n)(1 − (n−1)/(N−1)) tr V(w),
 * to the trace of the injected noise covariance, 2ε. V is the covariance of the per-example gradients at w.
 */
function noiseRatio(eps: number, n: number, w: [number, number]) {
  const grads = DATA.map((_, i) => exampleGrad(w, i))
  const m0 = grads.reduce((s, d) => s + d[0], 0) / N
  const m1 = grads.reduce((s, d) => s + d[1], 0) / N
  const trV = grads.reduce((s, d) => s + (d[0] - m0) ** 2 + (d[1] - m1) ** 2, 0) / N
  const fpc = 1 - (n - 1) / (N - 1)
  return (((eps * eps) / 4) * ((N * N) / n) * fpc * trV) / (2 * eps)
}

const SURFACE = heatmap(EXACT.z, { x: W0, y: W1, ramp: palette.sequential, label: 'posterior (relative)' })

export function SgldLogistic() {
  const t = useTokens()
  const { values, set } = useParams({
    batch: '5' as Batch,
    chains: 4,
    noise: true as boolean,
    a: 0.05,
    gamma: 0.33,
    steps: 2000,
    seed: 1,
    s0: 0,
    s1: 0,
  })
  const n = Number(values.batch)

  // Each chain has its own random stream and starts at the common start point.
  const runs = useMemo(
    () =>
      Array.from({ length: values.chains }, (_, k) =>
        sgld(values.a, values.gamma, n, values.steps, values.noise, [values.s0, values.s1], values.seed * 1000 + k),
      ),
    [values.chains, values.a, values.gamma, n, values.steps, values.noise, values.s0, values.s1, values.seed],
  )
  const run = runs[0]

  const { kept, stride, mean, sd0, rhat } = useMemo(() => {
    // Discard the first quarter of each chain as burn-in; pool and average the rest.
    const kept = runs.map((r) => {
      const from = Math.floor(r.path.x.length / 4)
      return { from, x: r.path.x.slice(from), y: r.path.y.slice(from) }
    })
    const xs = kept.flatMap((c) => c.x)
    const ys = kept.flatMap((c) => c.y)
    const k = xs.length || 1
    const mean = [xs.reduce((s, v) => s + v, 0) / k, ys.reduce((s, v) => s + v, 0) / k]
    const sd0 = Math.sqrt(xs.reduce((s, v) => s + (v - mean[0]) ** 2, 0) / k)
    // Split R̂ needs chains of equal length; a diverged chain stops early and has no R̂.
    const equal = kept.every((c) => c.x.length === kept[0].x.length) && kept[0].x.length >= 4
    const rhat = equal ? Math.max(splitRhat(kept.map((c) => c.x)), splitRhat(kept.map((c) => c.y))) : null
    const stride = Math.max(1, Math.ceil(xs.length / SHOWN))
    return { kept, stride, mean, sd0, rhat }
  }, [runs])

  // New chains restart the player at step 0; dragging the start keeps the frame, so the drag shows its effect.
  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [values.batch, values.chains, values.noise, values.a, values.gamma, values.steps, values.seed, pause, seek])
  const now = stepsAt(playback.frame, values.steps)

  // Drawing only, up to the current step: each burn-in path is thinned to about BURN_POINTS points, the kept samples
  // to about SHOWN in all; the burn-in paths are one curve broken between chains, so the legend lists it once.
  const { burn, samples, current } = useMemo(() => {
    const bx: number[] = []
    const by: number[] = []
    const sx: number[] = []
    const sy: number[] = []
    runs.forEach((r, j) => {
      const { from } = kept[j]
      const last = Math.min(now, r.path.x.length - 1)
      const burnStride = Math.max(1, Math.ceil(from / BURN_POINTS))
      for (let i = 0; i <= Math.min(from, last); i += burnStride) {
        bx.push(r.path.x[i])
        by.push(r.path.y[i])
      }
      if (last < from) {
        bx.push(r.path.x[last])
        by.push(r.path.y[last])
      }
      bx.push(NaN)
      by.push(NaN)
      for (let i = from; i <= last; i += stride) {
        sx.push(r.path.x[i])
        sy.push(r.path.y[i])
      }
    })
    const current = {
      x: runs.map((r) => r.path.x[Math.min(now, r.path.x.length - 1)]),
      y: runs.map((r) => r.path.y[Math.min(now, r.path.y.length - 1)]),
    }
    return { burn: { x: bx, y: by }, samples: { x: sx, y: sy }, current }
  }, [runs, kept, stride, now])

  const ratio = noiseRatio(run.eps, n, run.end)

  const build = useCallback(
    (fig: Figure) => {
      const many = runs.length > 1
      return cartesian(
        [
          SURFACE,
          lines([
            {
              name: 'burn-in',
              x: burn.x,
              y: burn.y,
              colour: t.tab2,
              ...(many ? { width: 1, opacity: 0.45 } : { width: 2 }),
            },
          ]),
          ...(samples.x.length > 0
            ? [points([{ name: 'kept samples', x: samples.x, y: samples.y, colour: t.tab1, size: 4 }])]
            : []),
          points([{ name: 'current state', x: current.x, y: current.y, colour: t.fg, symbol: 'diamond', size: 8 }]),
        ],
        { figure: fig, x: { label: '$w_1$', limits: [-0.5, 5.5] }, y: { label: '$w_2$', limits: [-3.5, 1.5] } },
      )
    },
    [runs, burn, samples, current, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="SGLD on a Bayesian logistic regression"
      playback={playback}
      caption="The shaded grid is the exact posterior of the two weights of a logistic regression on 50 points with prior $\mathcal{N}(0, 4I)$. SGLD takes minibatch gradient steps of size $\varepsilon_t = a(1 + t/100)^{-\gamma}$ and adds $\mathcal{N}(0, \varepsilon_t I)$ noise. Several chains run from the same start, each with its own random stream; their burn-in paths (the first quarter of each run) are the thin green lines, and the chains field sets how many run. Drag the start point (green), and play to watch the chains move to their current states (ink diamonds). The kept samples (orange), pooled over the chains, cover the posterior, and their mean and spread match the exact values. Split $\hat{R}$ compares the kept samples of the chains: near 1 they agree. Switching the noise off turns SGLD into minibatch SGD: the chain settles near the posterior mode and its spread shrinks to the small jitter left by minibatch noise, far below the posterior spread. With $\gamma = 0$ and a large $a$ the step stays large, the minibatch noise stays comparable to the injected noise, and the samples spread too wide. The last readout compares the two noise sources at the final step of the first chain."
      controls={
        <>
          <Choice
            label="minibatch size $n$"
            value={values.batch}
            options={BATCH_OPTIONS}
            onChange={(v) => set({ batch: v })}
          />
          <NumberField
            label="chains"
            value={values.chains}
            onChange={(v) => set({ chains: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
          <Toggle label="inject Langevin noise" value={values.noise} onChange={(v) => set({ noise: v })} />
          <NumberField
            label="initial step $a$"
            value={values.a}
            onChange={(v) => set({ a: v })}
            min={0.005}
            max={0.3}
            step={0.005}
            format={(v) => v.toFixed(3)}
          />
          <NumberField
            label="decay exponent $\gamma$"
            value={values.gamma}
            onChange={(v) => set({ gamma: v })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField
            label="iterations"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={5000}
            step={10}
            integer
          />
          <NumberField
            label="noise seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `step ${stepsAt(f, values.steps)}`} />
          </div>
        </>
      }
      readouts={[
        {
          label: 'posterior mean (exact → SGLD)',
          value: `(${formatNumber(EXACT.mean[0])}, ${formatNumber(EXACT.mean[1])}) → (${formatNumber(mean[0])}, ${formatNumber(mean[1])})`,
        },
        { label: 'sd of $w_1$ (exact → SGLD)', value: `${formatNumber(EXACT.sd0)} → ${formatNumber(sd0)}` },
        { label: 'split $\\hat{R}$ (worse weight)', value: rhat === null ? 'a chain diverged' : formatNumber(rhat) },
        { label: 'final step $\\varepsilon_t$', value: run.eps.toExponential(2) },
        {
          label: 'minibatch / injected noise variance',
          value: values.noise ? formatNumber(ratio) : 'no injected noise',
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 420}
        build={build}
        overlay={
          <DraggablePoints
            points={[[values.s0, values.s1]]}
            constrain={chain(onGrid(0.05), inBox([-0.5, 5.5], [-3.5, 1.5]))}
            onChange={(pts) => {
              const p = pts[0]
              if (p) set({ s0: p[0], s1: p[1] })
            }}
            colour={t.tab2}
            labels={['start']}
          />
        }
      />
    </FigureFrame>
  )
}

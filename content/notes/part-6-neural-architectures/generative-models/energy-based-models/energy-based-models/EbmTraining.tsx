import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, histogram as histogramLayer, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { histogram as histogramOf } from 'omai-engine/stats'
import { item, linspace, toFlat } from 'omai-engine/tensor'

/**
 * A one-dimensional energy-based model: E_θ(x) = x²/18 + Σ_k θ_k φ_k(x), with nine Gaussian bumps φ_k of width 0.6
 * centred on −3, …, 3. The fixed quadratic keeps the density normalisable for every θ.
 */
const CENTRES = toFlat(linspace(-3, 3, 9))
const BW = 0.6
const CONF = 1 / 18
const K = CENTRES.length
const LO = -4.5
const HI = 4.5
const GRID = toFlat(linspace(LO, HI, 181))
const DX = GRID[1] - GRID[0]
const ITERATIONS = 200
const NEG = 64
const LR = 0.5

const features = (x: number) => CENTRES.map((c) => Math.exp(-((x - c) ** 2) / (2 * BW * BW)))
const energy = (x: number, th: number[]) => {
  const f = features(x)
  return CONF * x * x + f.reduce((s, v, k) => s + v * th[k], 0)
}
const energyGrad = (x: number, th: number[]) =>
  2 * CONF * x +
  CENTRES.reduce((s, c, k) => s - th[k] * Math.exp(-((x - c) ** 2) / (2 * BW * BW)) * ((x - c) / (BW * BW)), 0)

// Training data: 600 draws from a two-component mixture.
const DATA = (() => {
  const g = new Generator(11)
  return Array.from({ length: 600 }, (_, i) =>
    i % 2 === 0 ? -1.5 + 0.45 * item(g.normal([])) : 1.2 + 0.6 * item(g.normal([])),
  )
})()
const DATA_FEATURES = DATA.map(features)
const DATA_MEAN_FEATURES = CENTRES.map((_, k) => DATA_FEATURES.reduce((s, f) => s + f[k], 0) / DATA.length)

/** Normalised model density on the grid and the average negative log-likelihood of the data. */
function densityAndNll(th: number[]) {
  const e = GRID.map((x) => energy(x, th))
  const lo = Math.min(...e)
  const w = e.map((v) => Math.exp(-(v - lo)))
  const z = w.reduce((s, v) => s + v, 0) * DX
  const logZ = Math.log(z) - lo
  const meanE = DATA.reduce((s, x) => s + energy(x, th), 0) / DATA.length
  return { density: w.map((v) => v / z), nll: meanE + logZ }
}

/** The maximum-likelihood θ in this family, by gradient ascent with exact expectations on the grid. */
const EXACT_NLL = (() => {
  const th = new Array<number>(K).fill(0)
  const gridFeatures = GRID.map(features)
  for (let it = 0; it < 1500; it++) {
    const { density } = densityAndNll(th)
    for (let k = 0; k < K; k++) {
      const model = gridFeatures.reduce((s, f, i) => s + f[k] * density[i] * DX, 0)
      th[k] += 1.5 * (model - DATA_MEAN_FEATURES[k])
    }
  }
  return densityAndNll(th).nll
})()

type Sampler = 'short-run' | 'persistent' | 'cd'

/**
 * Stochastic maximum likelihood. Each iteration draws negative samples by `steps` Langevin updates
 * x ← x − h∇E(x) + s√(2h)ξ, then moves θ by LR × (mean features of negatives − mean features of a data batch), which is
 * the gradient of the average log-likelihood with the model expectation replaced by the sample average.
 */
function train(sampler: Sampler, steps: number, h: number, s: number, seed: number) {
  const g = new Generator(keyFromPath(0, seed))
  const th = new Array<number>(K).fill(0)
  let buffer = Array.from({ length: NEG }, () => LO + (HI - LO) * item(g.uniform([])))
  const thetas: number[][] = [th.slice()]
  const negatives: number[][] = [buffer.slice()]
  const phases: { pos: number; neg: number }[] = []
  const sd = s * Math.sqrt(2 * h)
  for (let it = 0; it < ITERATIONS; it++) {
    let x: number[]
    if (sampler === 'short-run') x = Array.from({ length: NEG }, () => LO + (HI - LO) * item(g.uniform([])))
    else if (sampler === 'persistent') x = buffer
    else x = Array.from({ length: NEG }, () => DATA[Math.floor(item(g.uniform([])) * DATA.length)])
    x = x.map((v) => {
      let u = v
      for (let t = 0; t < steps; t++) u = u - h * energyGrad(u, th) + sd * item(g.normal([]))
      // Keep diverged chains finite so that one bad sample shows up as a bad update rather than NaN.
      return Math.max(-50, Math.min(50, u))
    })
    buffer = x
    const pos = Array.from({ length: NEG }, () => Math.floor(item(g.uniform([])) * DATA.length))
    const negF = x.map(features)
    phases.push({
      pos: pos.reduce((acc, i) => acc + energy(DATA[i], th), 0) / NEG,
      neg: x.reduce((acc, v) => acc + energy(v, th), 0) / NEG,
    })
    for (let k = 0; k < K; k++) {
      const model = negF.reduce((acc, f) => acc + f[k], 0) / NEG
      const data = pos.reduce((acc, i) => acc + DATA_FEATURES[i][k], 0) / NEG
      th[k] += LR * (model - data)
    }
    thetas.push(th.slice())
    negatives.push(x.slice())
  }
  const nll = thetas.map((t) => densityAndNll(t).nll)
  return { thetas, negatives, phases, nll }
}

const BINS = toFlat(linspace(LO, HI, 37))
const BIN_CENTRES = BINS.slice(0, -1).map((b, i) => (b + BINS[i + 1]) / 2)
const BIN_WIDTH = BINS[1] - BINS[0]
/** Counts in the 36 bins on [LO, HI] over all the points, so mass outside the window is missing (not renormalised). */
const histogram = (xs: number[]) =>
  Array.from(toFlat(histogramOf(xs, { bins: 36, range: [LO, HI] }).counts), (c) => c / (xs.length * BIN_WIDTH))
const ITERATION_AXIS = Array.from({ length: ITERATIONS + 1 }, (_, i) => i)
const SAMPLERS: { value: Sampler; label: string }[] = [
  { value: 'short-run', label: 'short-run from noise' },
  { value: 'persistent', label: 'persistent (PCD)' },
  { value: 'cd', label: 'from data (CD)' },
]

export function EbmTraining() {
  const { values: state, set } = useParams({
    sampler: 'persistent' as Sampler,
    steps: 20,
    h: 0.05,
    s: 1,
    seed: 1,
  })
  const t = useTokens()

  const run = useMemo(
    () => train(state.sampler, state.steps, state.h, state.s, state.seed),
    [state.sampler, state.steps, state.h, state.s, state.seed],
  )
  // Play the training run iteration by iteration; a new run returns to iteration 0.
  const playback = usePlayback(ITERATIONS + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const it = playback.frame
  const phase = run.phases[Math.max(0, it - 1)]

  // The data histogram never changes: one layer, built once.
  const dataBars = useMemo(
    () =>
      histogramLayer(DATA, {
        name: 'data',
        bins: BINS,
        weights: DATA.map(() => 1 / (DATA.length * BIN_WIDTH)),
        colour: t.muted,
      }),
    [t.muted],
  )
  const buildDensity = useCallback(
    (fig: Figure) => {
      const { density } = densityAndNll(run.thetas[it])
      return cartesian(
        [
          dataBars,
          lines([
            {
              name: 'Langevin samples',
              x: BIN_CENTRES,
              y: histogram(run.negatives[it]),
              colour: t.tab1,
              dash: 'dashed',
            },
            { name: 'model density', x: GRID, y: density, colour: t.tab0 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [LO, HI] }, y: { label: 'density', limits: [0, 0.8] } },
      )
    },
    [run, it, dataBars, t],
  )
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'data negative log-likelihood',
              x: ITERATION_AXIS,
              y: run.nll.map((v) => Math.min(v, 3)),
              colour: t.tab0,
            },
            {
              name: 'maximum-likelihood optimum',
              x: [0, ITERATIONS],
              y: [EXACT_NLL, EXACT_NLL],
              colour: t.fg,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'training iteration', limits: [0, ITERATIONS] },
          y: { label: 'negative log-likelihood', limits: [1.3, 3] },
        },
      ),
    [run, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Training a one-dimensional energy-based model with Langevin samples"
      controls={
        <>
          <Select
            label="negative samples"
            value={state.sampler}
            options={SAMPLERS}
            onChange={(v) => set({ sampler: v })}
          />
          <NumberField
            label="Langevin steps per iteration"
            value={state.steps}
            onChange={(v) => set({ steps: v })}
            min={1}
            max={60}
            step={1}
            integer
          />
          <NumberField
            label="Langevin step $h$"
            value={state.h}
            onChange={(v) => set({ h: v })}
            min={0.01}
            max={0.2}
            step={0.01}
          />
          <NumberField
            label="noise scale $s$"
            value={state.s}
            onChange={(v) => set({ s: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
          <Player controller={playback} stamp={(f) => `iteration ${f}`} />
        </>
      }
      playback={playback}
      readouts={[
        { label: 'negative log-likelihood', value: formatNumber(run.nll[it]) },
        { label: 'maximum-likelihood optimum', value: formatNumber(EXACT_NLL) },
        { label: 'mean energy of data', value: phase ? formatNumber(phase.pos) : '—' },
        { label: 'mean energy of samples', value: phase ? formatNumber(phase.neg) : '—' },
      ]}
      caption="The energy is a fixed quadratic plus nine learned Gaussian bumps. Each training iteration runs Langevin chains to draw negative samples, then lowers the energy where the data are and raises it where the samples are. Left: grey bars are the data (positive phase), the orange dashed line the Langevin samples (negative phase) and the blue line the model density. Right: the data negative log-likelihood (blue) against the maximum-likelihood optimum (ink, dashed); play to watch training unfold, or drag the iteration line. Persistent chains with $s = 1$ fit the data and approach the maximum-likelihood optimum. Short-run chains restarted from uniform noise learn a model whose 20-step samples match the data closely while the density $p_\theta$ itself fits worse than with persistent chains; with only a few steps the density drifts far from the data. Lowering the noise scale $s$ makes the samples cluster at the modes of the energy, so the model is pushed to spread its density out and the fit degrades. Contrastive divergence starts its chains at the data; with few steps they stay near the data, so the energy far from the data is never corrected."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 340} build={buildDensity} />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 340}
          build={buildLoss}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={it}
              onChange={(v) => {
                pause()
                seek(Math.min(ITERATIONS, Math.max(0, Math.round(v))))
              }}
              min={0}
              max={ITERATIONS}
              step={1}
              label={`iteration ${it}`}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

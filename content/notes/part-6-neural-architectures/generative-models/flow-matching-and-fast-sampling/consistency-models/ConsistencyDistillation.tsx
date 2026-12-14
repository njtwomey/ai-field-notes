import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath, normal } from 'omai-engine/random'
import type { Params } from 'omai-engine/nn'
import { heunStep } from 'omai-engine/stochastic'
import { add, mul, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { contentStage } from '@/workers/stage'
import { MIXTURE_1D } from '../_shared/exact-flows'
import { jobReadouts, useLastResult } from '../_shared/figure-hooks'
import type { ConsistencyInput, ConsistencyResult } from '../_shared/few-step.stage'
import {
  column,
  consistencyFunction,
  EDM,
  exactDenoiser,
  karrasGrid,
  REFERENCE,
  SIGMA_MAX,
  SIGMA_MIN,
  studentNetwork,
  w1,
} from '../_shared/few-step'
import { unpackParams } from '../_shared/velocity-net'

const LEVELS = karrasGrid(96).slice(0, 96)
const LOG_LEVELS = LEVELS.map(Math.log10)
const STARTS = Array.from({ length: 24 }, (_, i) => -2.2 + (4.4 * i) / 23)
const SAMPLES = 2000
const Z1 = normal(keyFromPath(0, 71), [SAMPLES, 1])
const Z2 = normal(keyFromPath(0, 72), [SAMPLES, 1])
const GRID = Array.from({ length: 241 }, (_, i) => -3 + (5.5 * i) / 240)
const DENSITY = Array.from(
  toFlat(
    MIXTURE_1D.logDensity(
      GRID.map((x) => [x]),
      EDM,
      SIGMA_MIN,
    ),
  ),
  Math.exp,
)
const BINS = Array.from({ length: 56 }, (_, i) => -3 + (5.5 * i) / 55)

/** The plotted coordinate x / √(1 + σ²), which keeps every noise level on one scale and equals x near σ = 0. */
const scaled = (x: number, sigma: number) => x / Math.sqrt(1 + sigma * sigma)

/** Exact probability-flow trajectories of the mixture (Heun on 96 Karras levels), one row per level. */
const TRAJECTORIES: number[][] = (() => {
  let x: Value = column(STARTS.map((z) => z * SIGMA_MAX))
  const rows = [Array.from(toFlat(x))]
  for (let i = 0; i + 1 < LEVELS.length; i++) {
    x = heunStep(exactDenoiser, x, LEVELS[i] ?? 0, LEVELS[i + 1] ?? 0)
    rows.push(Array.from(toFlat(x)))
  }
  return rows
})()

/** A consistency model distilled from the exact probability-flow ODE in the worker, sampled in one and two steps. */
export function ConsistencyDistillation() {
  const t = useTokens()
  const { values, set } = useParams({ steps: 1000, rate: 0.01, ema: 0.95, tau: 2, logSigma: 0.3 })
  const { steps, rate, ema } = values
  const stages = useMemo(() => {
    const input: ConsistencyInput = { steps, rate, ema }
    return [
      contentStage<undefined, ConsistencyResult>({
        name: 'consistency distillation',
        module: 'flow-matching-and-fast-sampling/_shared/few-step',
        fn: 'trainConsistency',
        input: () => input,
      }),
    ]
  }, [steps, rate, ema])
  const job = useJob<ConsistencyResult>({ stages, inputs: [steps, rate, ema] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const params = useMemo(
    () => (run ? unpackParams(run.params, studentNetwork('consistency').module.params as Params) : undefined),
    [run],
  )

  // The level on the grid nearest the dragged line.
  const level = useMemo(() => {
    let best = 0
    LOG_LEVELS.forEach((l, i) => {
      if (Math.abs(l - values.logSigma) < Math.abs((LOG_LEVELS[best] ?? 0) - values.logSigma)) best = i
    })
    return best
  }, [values.logSigma])
  const sigma = LEVELS[level] ?? 1
  const here = TRAJECTORIES[level] ?? []
  const origin = TRAJECTORIES.at(-1) ?? []

  const jumps = useMemo(() => {
    if (!params) return []
    return Array.from(toFlat(consistencyFunction(params, column(here), sigma)))
  }, [params, here, sigma])

  const samples = useMemo(() => {
    if (!params) return { one: [] as number[], two: [] as number[] }
    const oneStep = consistencyFunction(params, mul(Z1, SIGMA_MAX), SIGMA_MAX)
    const tau = Math.min(Math.max(values.tau, 0.01), SIGMA_MAX)
    const renoised = add(oneStep, mul(Z2, Math.sqrt(Math.max(tau * tau - SIGMA_MIN * SIGMA_MIN, 0))))
    const twoStep = consistencyFunction(params, renoised, tau)
    return { one: Array.from(toFlat(oneStep)), two: Array.from(toFlat(twoStep)) }
  }, [params, values.tau])

  const error = jumps.length
    ? jumps.reduce((s, f, i) => s + Math.abs(f - (origin[i] ?? 0)), 0) / jumps.length
    : undefined
  const distances = useMemo(
    () =>
      samples.one.length
        ? { one: w1(tensor(samples.one), REFERENCE), two: w1(tensor(samples.two), REFERENCE) }
        : undefined,
    [samples],
  )

  const buildPlane = useCallback(
    (fig: Figure) => {
      const paths = STARTS.map((_, j): Curve => ({
        name: 'probability-flow trajectories',
        x: LOG_LEVELS,
        y: TRAJECTORIES.map((row, i) => scaled(row[j] ?? 0, LEVELS[i] ?? 0)),
        colour: t.tab0,
        width: 1,
      }))
      const left = Math.log10(SIGMA_MIN)
      const arrows = jumps.map((f, j): Curve => ({
        name: 'consistency function',
        x: [Math.log10(sigma), left],
        y: [scaled(here[j] ?? 0, sigma), f],
        colour: t.tab1,
        width: 1,
        dash: [4, 3],
      }))
      return cartesian(
        [
          lines(paths),
          ...(arrows.length ? [lines(arrows)] : []),
          points([
            {
              name: 'points at $\\sigma$',
              x: here.map(() => Math.log10(sigma)),
              y: here.map((x) => scaled(x, sigma)),
              colour: t.fg,
              size: 5,
            },
          ]),
          ...(jumps.length
            ? [
                points([
                  {
                    name: '$f(x, \\sigma)$',
                    x: jumps.map(() => left),
                    y: jumps,
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 8,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: '$\\log_{10} \\sigma$ (noise level)', limits: [-2.8, 2] },
          y: { label: '$x / \\sqrt{1 + \\sigma^2}$', limits: [-3, 3] },
        },
      )
    },
    [jumps, here, sigma, t],
  )

  const buildSamples = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(samples.one.length
            ? [
                histogram(samples.one, { bins: BINS, density: true, name: 'one step', colour: t.tab1, opacity: 0.45 }),
                histogram(samples.two, { bins: BINS, density: true, name: 'two steps', colour: t.tab2, outline: true }),
              ]
            : []),
          lines([{ name: 'data density', x: GRID, y: DENSITY, colour: t.fg, width: 2 }]),
        ],
        {
          figure: fig,
          x: { label: '$x$', limits: [-3, 2.5] },
          y: { label: 'density', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [samples, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A consistency model maps every point of a trajectory to its origin"
      controls={
        <>
          <NumberField
            label="Training steps"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={100}
            max={4000}
            step={100}
            integer
            ladder={[300, 1000, 2000]}
          />
          <NumberField
            label="Learning rate"
            value={values.rate}
            onChange={(v) => set({ rate: v })}
            min={0.0005}
            max={0.05}
            step={0.0005}
            ladder={[0.003, 0.01]}
          />
          <NumberField
            label="EMA rate $\mu$"
            value={values.ema}
            onChange={(v) => set({ ema: v })}
            min={0}
            max={0.999}
            step={0.005}
            ladder={[0, 0.9, 0.95, 0.99]}
          />
          <NumberField
            label="Re-noise level $\tau$"
            value={values.tau}
            onChange={(v) => set({ tau: v })}
            min={0.05}
            max={20}
            step={0.05}
            ladder={[0.3, 0.8, 2]}
          />
        </>
      }
      readouts={[
        { label: '$\\sigma$ at the line', value: formatNumber(sigma) },
        { label: 'mean $|f(x, \\sigma) - \\text{origin}|$', value: error === undefined ? '—' : formatNumber(error) },
        { label: '$W_1$ one step', value: distances ? formatNumber(distances.one) : '—' },
        { label: '$W_1$ two steps', value: distances ? formatNumber(distances.two) : '—' },
        ...jobReadouts(job),
      ]}
      caption="Left: exact probability-flow trajectories of a two-mode mixture in one dimension (blue), drawn against the logarithm of the noise level $\sigma$, from $\sigma = 80$ on the right to $\sigma = 0.002$ on the left; the vertical axis divides $x$ by $\sqrt{1 + \sigma^2}$ so that every level fits. Drag the vertical line to choose $\sigma$. The ink dots are the points of the trajectories at that $\sigma$, and the orange dashed lines join each one to its image under the trained consistency function, an ink diamond at the left edge. A perfect consistency function sends every dot to the left end of its own trajectory. Right: 2,000 samples from one evaluation (orange, shaded) and from two, re-noising the first output to $\tau$ (green outline), against the data density (ink). The model is trained by consistency distillation against the exact ODE, with 18 noise levels and an EMA target network."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1}
          build={buildPlane}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={values.logSigma}
              onChange={(v) => set({ logSigma: v })}
              min={Math.log10(SIGMA_MIN)}
              max={Math.log10(SIGMA_MAX)}
              step={0.01}
              label="$\sigma$"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildSamples} />
      </div>
    </FigureFrame>
  )
}

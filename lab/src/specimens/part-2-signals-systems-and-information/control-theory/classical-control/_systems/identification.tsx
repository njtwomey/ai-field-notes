/**
 * "System identification": a known second-order discrete system driven by a random binary input, with equation,
 * coloured or output noise; ARX by least squares, ARMAX by the prediction-error method and N4SID recover it
 * (omai-engine's `arx`, `gaussNewtonAlgorithm` on the ARMAX prediction errors and `n4sid`, in `identification-fit.ts`,
 * run in a worker), with model-order selection by AIC and by the singular values of the subspace projection.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points, polygons, referenceLines } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useHeldRange } from '@lab/kit/plot/data'
import type { IdInput, IdModel, IdResult, Noise } from './identification-fit'

const fmt = (v: number) => formatNumber(v)
const NOISE: { value: Noise; label: string }[] = [
  { value: 'equation', label: 'equation noise e/A (ARX is right)' },
  { value: 'coloured', label: 'coloured noise Ce/A (ARMAX is right)' },
  { value: 'output', label: 'output noise e (output error)' },
]
const CIRCLE = Array.from({ length: 121 }, (_, k) => (2 * Math.PI * k) / 120)
const METHODS = ['ARX', 'ARMAX (PEM)', 'N4SID'] as const

/** A value that follows another after it has stopped changing for `ms` (one worker per rested setting). */
function useSettled<T>(value: T, ms = 250): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** Keep the last finished value while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const NONE: IdResult = {
  input: { noise: 'coloured', sigma: 0, samples: 0, seed: 0, order: 0, horizon: 0, pemSteps: 0 },
  truth: { step: [], poles: { re: [], im: [] } },
  arx: null,
  pem: null,
  sub: null,
  selection: [],
  sv: [],
  pemLoss: [],
}

const formatPoles = (m: IdModel | null) =>
  m
    ? m.poles.re
        .map((re, j) => `${fmt(re)}${(m.poles.im[j] ?? 0) >= 0 ? '+' : '−'}${fmt(Math.abs(m.poles.im[j] ?? 0))}i`)
        .join(', ')
    : '—'

export function IdentificationSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({
    noise: 'coloured' as Noise,
    sigma: 0.5,
    samples: 600,
    seed: 0,
    order: 2,
    horizon: 10,
    pemSteps: 30,
  })
  const { noise, sigma, samples, seed, order, horizon, pemSteps } = values
  const input = useMemo<IdInput>(
    () => ({ noise, sigma, samples, seed, order, horizon, pemSteps }),
    [noise, sigma, samples, seed, order, horizon, pemSteps],
  )
  const settled = useSettled(input)
  // ARMAX by Gauss–Newton through automatic differentiation takes up to many seconds: it runs in a worker, and the last
  // finished fit stays drawn (faded) while a new one goes.
  const stages = useMemo(
    () => [
      workerStage<unknown, IdResult>({
        name: 'identifying',
        createWorker: () => new Worker(new URL('./identification.worker.ts', import.meta.url), { type: 'module' }),
        input: (): IdInput => settled,
      }),
    ],
    [settled],
  )
  const job = useJob<IdResult>({ stages, inputs: [settled] })
  const fits = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  const stale = job.phase === 'running'
  const opacity = stale ? 0.4 : 1
  const models = [fits.arx, fits.pem, fits.sub] as const
  const k = fits.truth.step.map((_, i) => i)
  const aic = fits.selection.map((s) => s.aic)
  const best = fits.selection.reduce<{ order: number; aic: number } | null>(
    (a, b) => (a === null || b.aic < a.aic ? b : a),
    null,
  )
  // AIC and log σ share one axis by rescaling log σ to AIC's range.
  const svLog = fits.sv.map((v) => Math.log10(Math.max(v, 1e-12)))
  const lo = aic.length ? Math.min(...aic) : 0
  const hi = aic.length ? Math.max(...aic) : 1
  const top = svLog.slice(0, 8)
  const slo = top.length ? Math.min(...top) : 0
  const shi = svLog.length ? Math.max(...svLog) : 1
  const svScaled = top.map((v) => lo + ((v - slo) / (shi - slo || 1)) * (hi - lo))
  const arxLoss = fits.arx?.loss ?? Number.NaN

  const fin = (v: number[]) => v.filter(Number.isFinite)
  const stepRange = useHeldRange(
    padRange(extentOf(fin([...fits.truth.step, ...models.flatMap((m) => m?.step ?? [])])) ?? [0, 1], 0.05),
    noise,
  )
  const critRange = useHeldRange(padRange(extentOf(fin([...aic, ...svScaled])) ?? [0, 1], 0.05), `${noise}${samples}`)
  const lossRange = useHeldRange(
    extentOf(fin([...fits.pemLoss, arxLoss]).filter((v) => v > 0)) ?? [0.1, 1],
    `${noise}${order}`,
  )
  const buildSteps = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true', x: k, y: fits.truth.step, colour: tk.fg },
            ...METHODS.flatMap((name, j) => {
              const m = models[j]
              return m
                ? [
                    {
                      name,
                      x: k,
                      y: m.step,
                      colour: [tk.tab0, tk.tab1, tk.tab2][j],
                      dash: j === 2 ? ('dashed' as const) : undefined,
                      opacity,
                    },
                  ]
                : []
            }),
          ]),
        ],
        {
          figure: fig,
          title: 'step responses',
          x: { label: 'sample k' },
          y: { label: 'step response', limits: stepRange },
        },
      ),
    [fits, stepRange, opacity, tk],
  )
  const buildPoles = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'unit circle', x: CIRCLE.map(Math.cos), y: CIRCLE.map(Math.sin), colour: tk.muted }]),
          points([
            { name: 'true', x: fits.truth.poles.re, y: fits.truth.poles.im, colour: tk.fg, size: 7 },
            ...METHODS.map((name, j) => ({
              name,
              x: models[j]?.poles.re ?? [],
              y: models[j]?.poles.im ?? [],
              colour: [tk.tab0, tk.tab1, tk.tab2][j],
              size: 9,
              opacity,
            })).filter((s) => s.x.length > 0),
          ]),
        ],
        {
          figure: fig,
          title: 'poles in the z-plane',
          x: { label: 'Re z', limits: [-1.3, 1.3] },
          y: { label: 'Im z', limits: [-1.3, 1.3] },
          aspect: 'equal',
        },
      ),
    [fits, opacity, tk],
  )
  const buildOrder = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(svScaled.length > 0
            ? [
                polygons(
                  svScaled.map((v, i) => ({
                    name: i === 0 ? 'N4SID log σ (rescaled)' : undefined,
                    points: [
                      [i + 1 - 0.35, lo],
                      [i + 1 + 0.35, lo],
                      [i + 1 + 0.35, v],
                      [i + 1 - 0.35, v],
                    ] as [number, number][],
                    colour: tk.tab2,
                    opacity: 0.5 * opacity,
                    edges: false,
                  })),
                ),
              ]
            : []),
          ...(best ? [referenceLines({ x: [best.order] }, { colour: tk.muted, dash: 'dashed' })] : []),
          lines([
            { name: 'ARX AIC', x: fits.selection.map((s) => s.order), y: aic, colour: tk.tab0, markers: true, opacity },
          ]),
        ],
        {
          figure: fig,
          title: 'order selection',
          x: { label: 'model order', limits: [0.5, 8.5], ticks: { interval: 1 } },
          y: { label: 'AIC (ARX), log σ (N4SID)', limits: critRange },
        },
      ),
    [fits, svScaled, lo, best, aic, critRange, opacity, tk],
  )
  const buildPem = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(Number.isFinite(arxLoss) && arxLoss > 0
            ? [referenceLines({ y: [{ value: arxLoss, label: 'ARX loss' }] }, { colour: tk.muted, dash: 'dashed' })]
            : []),
          lines([
            {
              name: 'ARMAX loss',
              x: fits.pemLoss.map((_, i) => i),
              y: fits.pemLoss,
              colour: tk.tab1,
              markers: true,
              opacity,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'prediction-error method',
          x: { label: 'PEM iteration' },
          y: { label: 'mean squared prediction error', scale: 'log', limits: lossRange },
        },
      ),
    [fits, arxLoss, lossRange, opacity, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="System identification"
      purpose="A known system G = (q⁻¹ + 0.5q⁻²)/(1 − 1.5q⁻¹ + 0.7q⁻²) recovered from noisy input–output data: ARX in one least-squares solve, ARMAX by iterating the prediction-error method, and N4SID from an SVD. With coloured noise ARX is biased and ARMAX is not."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={4}>
            <Select label="noise" value={noise} options={NOISE} onChange={(v) => set({ noise: v })} />
            <NumberField
              label="noise σ"
              value={sigma}
              onChange={(v) => set({ sigma: v })}
              min={0}
              max={1.5}
              step={0.05}
            />
            <NumberField
              label="samples N"
              value={samples}
              onChange={(v) => set({ samples: v })}
              min={100}
              max={5000}
              integer
              ladder={[200, 600, 2000]}
              slider={false}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              integer
              slider={false}
            />
          </ControlPanel>
          <ControlPanel title="2 · models" columns={3}>
            <NumberField
              label="ARX / ARMAX order n (na = nb = nc)"
              value={order}
              onChange={(v) => set({ order: v })}
              min={1}
              max={6}
              step={1}
              integer
            />
            <NumberField
              label="N4SID horizon i"
              value={horizon}
              onChange={(v) => set({ horizon: v })}
              min={4}
              max={30}
              integer
              ladder={[6, 10, 15]}
              slider={false}
            />
            <NumberField
              label="PEM iterations"
              value={pemSteps}
              onChange={(v) => set({ pemSteps: v })}
              min={1}
              max={200}
              integer
              ladder={[10, 30, 100]}
              slider={false}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        {
          label: 'fit',
          value: stale ? `computing… ${Math.round(job.progress * 100)} %` : job.phase === 'error' ? 'failed' : 'done',
        },
        { label: 'ARX loss', value: fmt(arxLoss) },
        { label: 'ARMAX loss', value: fmt(fits.pem?.loss ?? Number.NaN) },
        { label: 'N4SID order (largest singular-value gap)', value: fits.sub ? fits.sub.order : 'failed' },
        { label: 'ARX order by AIC', value: best ? best.order : '—' },
        ...METHODS.map((name, j) => ({ label: `${name} poles`, value: formatPoles(models[j] ?? null) })),
        { label: 'true poles', value: formatPoles(fits.truth) },
      ]}
      caption={`N = ${samples} samples of a random ±1 input drive the true system; noise of standard deviation σ enters as chosen. Step responses: the truth in ink, each identified model in its colour. z-plane: true poles (ink), identified poles by method, the unit circle in grey. Order selection: ARX's Akaike criterion against the order (the minimum, marked, picks the order) and N4SID's singular values on a log scale rescaled onto the same axis (the order is where they drop). PEM: the prediction error of ARMAX falling over its damped Gauss–Newton iterations from the ARX start (the run stops early once it converges). Raise the order past 2 to see over-fitted models add poles that nearly cancel zeros; with coloured noise and low order, ARX's poles miss and ARMAX's do not. The fits run in a worker; the last one stays drawn, faded, while a new one computes.`}
    >
      <div className="grid gap-2 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={1.25} build={buildSteps} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={1.25} build={buildPoles} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={1.25} build={buildOrder} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={1.25} build={buildPem} />
      </div>
    </FigureFrame>
  )
}

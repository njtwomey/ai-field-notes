import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { contentStage } from '@/workers/stage'
import { linspace, toFlat } from 'omai-engine/tensor'
import type { GrowthFamily, GrowthFitInput, GrowthRun } from '../_shared/gamlss-growth.stage'
import { GROWTH_TRUTH } from '../_shared/growth-chart'

const AGES = Array.from(toFlat(linspace(0, 18, 91)))
const MAX_CYCLES = 60
const LEVELS = [0.03, 0.1, 0.25, 0.5, 0.75, 0.9, 0.97]
const SYMBOLS = ['μ', 'σ', 'ν']
const FAMILY_OPTIONS: { value: GrowthFamily; label: string }[] = [
  { value: 'normal', label: 'Normal' },
  { value: 'student-t', label: 'Student t' },
  { value: 'box-cox-cole-green', label: 'BCCG (LMS)' },
]
const SMOOTH_OPTIONS: { value: number; label: string }[] = [
  { value: 1, label: 'μ only' },
  { value: 2, label: 'μ and σ' },
  { value: 3, label: 'μ, σ and ν' },
]
const slotColour = (t: Tokens, k: number): string => [t.tab0, t.tab1, t.tab2][k] ?? t.fg

type Settings = { family: GrowthFamily; smooths: number; n: number; seed: number }

/** The true value of each family's parameters, where the family's parameter means what BCCG's does. */
function truth(family: GrowthFamily, k: number, a: number): number {
  if (family === 'box-cox-cole-green') return [GROWTH_TRUTH.mu, GROWTH_TRUTH.sigma, GROWTH_TRUTH.nu][k](a)
  if (k === 0) return GROWTH_TRUTH.centile(a, 0.5)
  return NaN
}

export function GamlssFit() {
  const { values, set } = useParams({
    family: 'box-cox-cole-green' as GrowthFamily,
    smooths: 3,
    n: 1000,
    seed: 1,
  })
  const tk = useTokens()
  const settings: Settings = useMemo(
    () => ({ family: values.family, smooths: values.smooths, n: values.n, seed: values.seed }),
    [values.family, values.smooths, values.n, values.seed],
  )
  // The fit runs in the stage worker when Fit is pressed (and once at the start); the last fit stays drawn meanwhile.
  const [request, setRequest] = useState<Settings>(settings)
  const stages = useMemo(
    () => [
      contentStage<undefined, GrowthRun>({
        name: 'fitting',
        module: 'generalised-additive-models/_shared/gamlss-growth',
        fn: 'fitGrowth',
        input: (): GrowthFitInput => ({ ...request, maxCycles: MAX_CYCLES, ages: AGES, levels: LEVELS }),
      }),
    ],
    [request],
  )
  const job = useJob<GrowthRun>({ stages, inputs: [stages] })
  const [run, setRun] = useState<GrowthRun | undefined>(undefined)
  if (job.phase === 'done' && job.result !== undefined && job.result !== run) setRun(job.result)
  const fitting = job.phase === 'running'
  const stale = !run || JSON.stringify(settings) !== JSON.stringify(run.settings)

  const steps = useMemo(() => run?.cycles ?? [], [run])
  const playback = usePlayback(Math.max(steps.length, 1), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const at = Math.max(0, Math.min(playback.frame, steps.length - 1))
  const view = steps[at]
  const deviance = useMemo(() => steps.map((c) => c.deviance), [steps])
  const cycles = useMemo(() => steps.map((_, t) => t), [steps])
  const K = run?.parameters.length ?? (request.family === 'normal' ? 2 : 3)
  const fixed = run?.settings.smooths ?? request.smooths
  const familyName = run?.settings.family ?? request.family
  const xs = useMemo(() => run?.x ?? [], [run])
  const ys = useMemo(() => run?.y ?? [], [run])

  const buildCentiles = useCallback(
    (fig: Figure) => {
      const joinAll = (cs: readonly ArrayLike<number>[]) => ({
        x: cs.flatMap((_, j) => (j === 0 ? AGES : [NaN, ...AGES])),
        y: cs.flatMap((c, j) => (j === 0 ? Array.from(c) : [NaN, ...Array.from(c)])),
      })
      const truths = [0.03, 0.5, 0.97].map((p) => GROWTH_TRUTH.centiles(AGES, p))
      const fitted = view
        ? [
            {
              name: 'fitted centiles',
              ...joinAll(view.centiles.filter((_, j) => LEVELS[j] !== 0.5)),
              colour: tk.tab0,
              width: 1,
            },
            { name: 'fitted centiles', x: AGES, y: view.centiles[LEVELS.indexOf(0.5)], colour: tk.tab0, width: 2.5 },
          ]
        : []
      return cartesian(
        [
          ...(xs.length > 0 ? [points([{ name: 'data', x: xs, y: ys, colour: tk.muted }])] : []),
          lines([
            ...fitted,
            { name: 'true centiles', ...joinAll(truths), colour: tk.fg, dash: 'dashed' as const, width: 1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'age (years)', limits: [0, 18] },
          y: { label: 'measurement', limits: [0, 110] },
        },
      )
    },
    [view, xs, ys, tk],
  )
  const buildParameter = useCallback(
    (k: number) => (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(view
              ? [
                  {
                    name: `fitted ${SYMBOLS[k]}${k < fixed ? '' : ' (constant: not smoothed)'}`,
                    x: AGES,
                    y: view.theta[k],
                    colour: slotColour(tk, k),
                    ...(k >= fixed ? { dash: 'dashed' as const } : {}),
                  },
                ]
              : []),
            {
              name: `true ${SYMBOLS[k]}`,
              x: AGES,
              y: AGES.map((a) => truth(familyName, k, a)),
              colour: tk.fg,
              dash: 'dashed' as const,
            },
          ]),
        ],
        {
          figure: fig,
          title: k < fixed ? SYMBOLS[k] : `${SYMBOLS[k]}: constant (not smoothed)`,
          legend: false,
          x: { label: 'age (years)', limits: [0, 18] },
          y: { label: SYMBOLS[k] },
        },
      ),
    [view, fixed, familyName, tk],
  )
  const parameterBuilds = useMemo(() => Array.from({ length: K }, (_, k) => buildParameter(k)), [K, buildParameter])
  const lastCycle = cycles[cycles.length - 1] ?? 1
  // From 50 below the lowest deviance to 300 above the first cycle's: the start (cycle 0) is far above.
  const devianceLimits = useMemo(
    (): [number, number] => [Math.min(...deviance) - 50, (deviance[1] ?? deviance[0]) + 300],
    [deviance],
  )
  const buildDeviance = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'global deviance', x: cycles, y: deviance, colour: tk.tab0, markers: true }]),
          ...(deviance.length > 0
            ? [
                points([
                  {
                    name: 'this cycle',
                    x: [cycles[at]],
                    y: [deviance[at]],
                    colour: tk.fg,
                    symbol: 'diamond' as const,
                    size: 16,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'RS cycle', limits: [0, lastCycle] },
          y: { label: 'global deviance', ...(deviance.length > 1 ? { limits: devianceLimits } : {}) },
        },
      ),
    [cycles, deviance, devianceLimits, at, lastCycle, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fitting centile curves by the RS algorithm"
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select
              label="family"
              value={values.family}
              options={FAMILY_OPTIONS}
              onChange={(v) => set({ family: v })}
            />
            <Select
              label="smooth parameters"
              value={values.smooths}
              options={SMOOTH_OPTIONS}
              onChange={(v) => set({ smooths: v })}
            />
            <NumberField
              label="n"
              value={values.n}
              onChange={(v) => set({ n: v })}
              min={100}
              max={5000}
              ladder={[300, 1000, 3000]}
              integer
            />
            <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} integer />
            <Button size="sm" variant={stale ? 'default' : 'outline'} onClick={() => setRequest(settings)}>
              Fit
            </Button>
          </div>
          <Player controller={playback} stamp={(f) => `RS cycle ${f}`} />
        </div>
      }
      caption={
        <>
          Synthetic growth data: a measurement against age drawn from a Box–Cox Cole–Green law whose median, spread and
          skewness all change with age. Choose a family and which parameters get a P-spline smooth (12 basis functions,
          λ by local maximum likelihood), press Fit, then step through the RS cycles. Top: the data with the fitted 3rd,
          10th, 25th, 50th, 75th, 90th and 97th centiles (thin), the median (thick) and the true 3rd, 50th and 97th
          centiles (dashed). Middle: the fitted parameter curves, with the truth dashed where the family&apos;s
          parameter means the same thing. Bottom: the global deviance per cycle. A Normal with constant σ follows the
          centre of the data, but its centiles are parallel and miss the growing, right-skewed spread; BCCG with smooth
          μ, σ and ν puts about 3% of the data below its 3rd centile and 3% above its 97th at every age.
        </>
      }
      readouts={[
        {
          label: 'cycle',
          value: fitting
            ? `fitting… ${Math.round(100 * job.progress)}%`
            : view
              ? `${at} of ${steps.length - 1}${stale ? ' (settings changed: press Fit)' : ''}`
              : '—',
        },
        { label: 'global deviance', value: view ? formatNumber(view.deviance) : '—' },
        { label: 'GAIC(2)', value: view ? formatNumber(view.gaic) : '—' },
        {
          label: 'EDF',
          value: view ? view.edf.map((e, k) => `${SYMBOLS[k]} ${formatNumber(e)}`).join(', ') : '—',
        },
        { label: 'below 3rd / above 97th, ages 0–6', value: view?.young ?? '—' },
        { label: 'below 3rd / above 97th, ages 12–18', value: view?.old ?? '—' },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 320} narrowAspect={1.3} build={buildCentiles} />
        <div className={K === 3 ? 'grid gap-2 md:grid-cols-3' : 'grid gap-2 md:grid-cols-2'}>
          {parameterBuilds.map((b, k) => (
            <ResponsiveChart key={k} className="min-w-0" aspect={(K === 3 ? 240 : 360) / 170} build={b} />
          ))}
        </div>
        <ResponsiveChart aspect={720 / 150} narrowAspect={2.4} build={buildDeviance} />
      </div>
    </FigureFrame>
  )
}

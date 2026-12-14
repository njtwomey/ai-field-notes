import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import type { TimeSpacing } from 'omai-engine/stochastic'
import { contentStage } from '@/workers/stage'
import { jobReadouts, useLastResult } from '../_shared/figure-hooks'
import {
  BUDGETS,
  STUDY_METHODS,
  type StudyInput,
  type StudyMethod,
  type StudyResult,
  type StudySchedule,
} from '../_shared/solver-study.stage'

const BOX = 3.5
/** Errors above this are drawn at it: second-order methods with two or three steps can miss by hundreds. */
const CLAMP = 10

const METHOD_NAMES: Record<StudyMethod, string> = {
  euler: 'Euler (first order)',
  ddim: 'DDIM (first order, exponential)',
  heun: 'Heun (second order)',
  dpm2: 'DPM-Solver-2 (second order, exponential)',
}
const SCHEDULES = [
  { value: 'edm' as StudySchedule, label: 'variance exploding (EDM)' },
  { value: 'vp' as StudySchedule, label: 'variance preserving (linear $\\beta$)' },
]
const SPACINGS = [
  { value: 'karras' as TimeSpacing, label: 'Karras ($\\rho = 7$)' },
  { value: 'logSnr' as TimeSpacing, label: 'uniform in log-SNR' },
  { value: 'uniform' as TimeSpacing, label: 'uniform in time' },
]
const METHODS = STUDY_METHODS.map((m) => ({ value: m, label: METHOD_NAMES[m] }))

/** Error against network evaluations of four probability-flow samplers on an exact score, computed in the worker. */
export function SolverComparison() {
  const t = useTokens()
  const { values, set } = useParams({
    schedule: 'edm' as StudySchedule,
    spacing: 'karras' as TimeSpacing,
    method: 'heun' as StudyMethod,
    budget: 32,
  })
  const { schedule, spacing } = values
  const stages = useMemo(() => {
    const input: StudyInput = { schedule, spacing }
    return [
      contentStage<undefined, StudyResult>({
        name: 'running the samplers',
        module: 'flow-matching-and-fast-sampling/_shared/solver-study',
        fn: 'compareSolvers',
        input: () => input,
      }),
    ]
  }, [schedule, spacing])
  const job = useJob<StudyResult>({ stages, inputs: [schedule, spacing] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)

  const colours: Record<StudyMethod, string> = useMemo(
    () => ({ euler: t.tab0, ddim: t.tab1, heun: t.tab2, dpm2: t.tab3 }),
    [t],
  )
  // The budget on the list nearest the typed one.
  const index = useMemo(() => {
    let best = 0
    BUDGETS.forEach((b, i) => {
      if (Math.abs(b - values.budget) < Math.abs((BUDGETS[best] ?? 0) - values.budget)) best = i
    })
    return best
  }, [values.budget])
  const chosen = run?.runs[values.method]

  const buildError = useCallback(
    (fig: Figure) => {
      const curves = run
        ? STUDY_METHODS.map((m): Curve => ({
            name: METHOD_NAMES[m],
            x: run.runs[m].nfe,
            y: run.runs[m].error.map((e) => Math.min(Math.max(e, 1e-4), CLAMP)),
            colour: colours[m],
            width: 2,
            markers: true,
          }))
        : []
      const nfe = chosen?.nfe[index]
      const err = chosen?.error[index]
      return cartesian(
        [
          ...(curves.length ? [lines(curves)] : []),
          ...(nfe !== undefined && err !== undefined
            ? [
                points([
                  {
                    name: 'shown on the right',
                    x: [nfe],
                    y: [Math.min(Math.max(err, 1e-4), CLAMP)],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 12,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'Error against network evaluations',
          x: { label: 'network evaluations (NFE)', scale: 'log', limits: [2, 64] },
          y: { label: 'RMS distance to the exact ODE solution', scale: 'log' },
        },
      )
    },
    [run, chosen, index, colours, t],
  )

  const buildSamples = useCallback(
    (fig: Figure) => {
      const reference = run?.reference ?? []
      const mine = chosen?.points[index] ?? []
      const visible = mine.map((p) => [
        Math.min(Math.max(p[0] ?? 0, -BOX), BOX),
        Math.min(Math.max(p[1] ?? 0, -BOX), BOX),
      ])
      const gaps = visible.slice(0, 80).map((p, i): Curve => ({
        name: 'error',
        x: [reference[i]?.[0] ?? 0, p[0] ?? 0],
        y: [reference[i]?.[1] ?? 0, p[1] ?? 0],
        colour: colours[values.method],
        width: 0.8,
      }))
      return cartesian(
        [
          ...(reference.length
            ? [
                points([
                  {
                    name: 'exact ODE solution',
                    x: reference.map((p) => p[0] ?? 0),
                    y: reference.map((p) => p[1] ?? 0),
                    colour: t.muted,
                    size: 4,
                  },
                ]),
              ]
            : []),
          ...(gaps.length ? [lines(gaps)] : []),
          ...(visible.length
            ? [
                points([
                  {
                    name: METHOD_NAMES[values.method],
                    x: visible.map((p) => p[0] ?? 0),
                    y: visible.map((p) => p[1] ?? 0),
                    colour: colours[values.method],
                    size: 4,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: `${METHOD_NAMES[values.method]}, ${chosen?.nfe[index] ?? '—'} evaluations`,
          aspect: 'equal',
          legend: false,
          x: { label: 'coordinate 1', limits: [-BOX, BOX] },
          y: { label: 'coordinate 2', limits: [-BOX, BOX] },
        },
      )
    },
    [run, chosen, index, colours, values.method, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Higher-order samplers reach the ODE's solution in fewer evaluations"
      controls={
        <>
          <Select
            label="Noise schedule"
            value={values.schedule}
            options={SCHEDULES}
            onChange={(v) => set({ schedule: v })}
          />
          <Select
            label="Step spacing"
            value={values.spacing}
            options={SPACINGS}
            onChange={(v) => set({ spacing: v })}
          />
          <Select label="Sampler shown" value={values.method} options={METHODS} onChange={(v) => set({ method: v })} />
          <NumberField
            label="Evaluations shown"
            value={values.budget}
            onChange={(v) => set({ budget: v })}
            min={2}
            max={64}
            step={1}
            integer
            ladder={[4, 10, 20, 64]}
          />
        </>
      }
      readouts={[
        { label: 'network evaluations', value: chosen ? String(chosen.nfe[index]) : '—' },
        { label: 'RMS error', value: chosen ? formatNumber(chosen.error[index] ?? 0) : '—' },
        ...jobReadouts(job),
      ]}
      caption={`Left: the root-mean-square distance between 200 samples and the exact solution of the probability-flow ODE from the same noise (a 512-step Heun run), against the number of network evaluations, for four samplers on a three-component Gaussian mixture whose exact score replaces a trained network, so every error is the solver's. Second-order methods use two evaluations per step except the last; errors above ${CLAMP} are drawn at ${CLAMP}. Right: the chosen sampler's samples at the chosen budget (in the sampler's colour) joined to their exact counterparts (grey). With a variance-exploding schedule DDIM and Euler coincide. With a good spacing the second-order methods overtake the first-order ones from about 20 evaluations and keep converging faster; with very few steps they overshoot.`}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1} build={buildError} />
        <ResponsiveChart className="min-w-0" square build={buildSamples} />
      </div>
    </FigureFrame>
  )
}

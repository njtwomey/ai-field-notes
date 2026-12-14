import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath, normal } from 'omai-engine/random'
import { mul, toFlat } from 'omai-engine/tensor'
import { contentStage } from '@/workers/stage'
import { MIXTURE_1D } from '../_shared/exact-flows'
import { jobReadouts, useLastResult } from '../_shared/figure-hooks'
import type { DistillationInput, DistillationResult } from '../_shared/few-step.stage'
import { ddimSample, type LevelDenoiser } from 'omai-engine/stochastic'
import type { Params } from 'omai-engine/nn'
import {
  EDM,
  exactDenoiser,
  karrasGrid,
  REFERENCE,
  SIGMA_MAX,
  SIGMA_MIN,
  studentDenoiser,
  studentNetwork,
  w1,
} from '../_shared/few-step'
import { unpackParams } from '../_shared/velocity-net'

const SAMPLES = 2000
const START = mul(normal(keyFromPath(0, 81), [SAMPLES, 1]), SIGMA_MAX)
const TEACHER_STEPS = [1, 2, 4, 8, 16, 32, 64]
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

/** Samples of a denoiser run as deterministic DDIM through a grid, from the shared noise. */
const sampleWith = (denoise: LevelDenoiser, grid: readonly number[]) =>
  Array.from(toFlat(ddimSample(denoise, grid, START)))

/** The teacher's quality at each number of steps: exact denoiser, DDIM, Karras spacing. */
const TEACHER = TEACHER_STEPS.map((n) => w1(sampleWith(exactDenoiser, karrasGrid(n)), REFERENCE))

type Shown = 'teacher' | 'p8' | 'p4' | 'p2' | 'p1' | 'direct'
const SHOWN: { value: Shown; label: string }[] = [
  { value: 'teacher', label: 'teacher, 16 DDIM steps' },
  { value: 'p8', label: 'progressive student, 8 steps' },
  { value: 'p4', label: 'progressive student, 4 steps' },
  { value: 'p2', label: 'progressive student, 2 steps' },
  { value: 'p1', label: 'progressive student, 1 step' },
  { value: 'direct', label: 'direct student, 1 step' },
]

/** Progressive distillation of a 16-step DDIM teacher into 8-, 4-, 2- and 1-step students, trained in the worker. */
export function ProgressiveDistillation() {
  const t = useTokens()
  const { values, set } = useParams({ stepsPerRound: 300, rate: 0.005, shown: 'p1' as Shown })
  const { stepsPerRound, rate } = values
  const stages = useMemo(() => {
    const input: DistillationInput = { stepsPerRound, rate }
    return [
      contentStage<undefined, DistillationResult>({
        name: 'distilling',
        module: 'flow-matching-and-fast-sampling/_shared/few-step',
        fn: 'distilProgressive',
        input: () => input,
      }),
    ]
  }, [stepsPerRound, rate])
  const job = useJob<DistillationResult>({ stages, inputs: [stepsPerRound, rate] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)

  // Every student's samples and distance to the data.
  const students = useMemo(() => {
    if (!run) return undefined
    const template = studentNetwork('edm').module.params as Params
    const rounds = run.rounds.map((r) => {
      const params = unpackParams(r.params, template)
      const samples = sampleWith((x, s) => studentDenoiser(params, x, s), r.grid)
      return { steps: r.grid.length - 1, samples, distance: w1(samples, REFERENCE) }
    })
    const params = unpackParams(run.direct, template)
    const samples = sampleWith((x, s) => studentDenoiser(params, x, s), [SIGMA_MAX, 0])
    return { rounds, direct: { steps: 1, samples, distance: w1(samples, REFERENCE) } }
  }, [run])
  const teacherSamples = useMemo(() => sampleWith(exactDenoiser, karrasGrid(16)), [])

  const shown = useMemo(() => {
    if (values.shown === 'teacher') return { steps: 16, samples: teacherSamples, distance: TEACHER[4] ?? 0 }
    if (!students) return undefined
    if (values.shown === 'direct') return students.direct
    const steps = Number(values.shown.slice(1))
    return students.rounds.find((r) => r.steps === steps)
  }, [values.shown, students, teacherSamples])

  const buildQuality = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [
        {
          name: 'teacher (exact denoiser, DDIM)',
          x: TEACHER_STEPS,
          y: TEACHER,
          colour: t.tab0,
          width: 2,
          markers: true,
        },
      ]
      if (students)
        curves.push({
          name: 'progressive students',
          x: students.rounds.map((r) => r.steps),
          y: students.rounds.map((r) => r.distance),
          colour: t.tab1,
          width: 2,
          markers: true,
        })
      return cartesian(
        [
          lines(curves),
          ...(students
            ? [points([{ name: 'direct student', x: [1], y: [students.direct.distance], colour: t.tab2, size: 9 }])]
            : []),
          ...(shown
            ? [
                points([
                  { name: 'shown', x: [shown.steps], y: [shown.distance], colour: t.fg, symbol: 'diamond', size: 12 },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'Sample quality against sampling steps',
          x: { label: 'sampling steps (network evaluations)', scale: 'log', limits: [1, 64] },
          y: { label: '1-Wasserstein distance to the data', limits: { kind: 'auto', includeZero: true } },
        },
      )
    },
    [students, shown, t],
  )

  const buildSamples = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(shown?.samples.length
            ? [histogram(shown.samples, { bins: BINS, density: true, name: 'samples', colour: t.tab1, opacity: 0.5 })]
            : []),
          lines([{ name: 'data density', x: GRID, y: DENSITY, colour: t.fg, width: 2 }]),
        ],
        {
          figure: fig,
          title: SHOWN.find((s) => s.value === values.shown)?.label ?? '',
          x: { label: '$x$', limits: [-3, 2.5] },
          y: { label: 'density', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [shown, values.shown, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Progressive distillation halves the sampling steps each round"
      controls={
        <>
          <NumberField
            label="Training steps per round"
            value={values.stepsPerRound}
            onChange={(v) => set({ stepsPerRound: v })}
            min={50}
            max={2000}
            step={50}
            integer
            ladder={[150, 300, 800]}
          />
          <NumberField
            label="Learning rate"
            value={values.rate}
            onChange={(v) => set({ rate: v })}
            min={0.0005}
            max={0.05}
            step={0.0005}
            ladder={[0.002, 0.005, 0.01]}
          />
          <Select label="Sampler shown" value={values.shown} options={SHOWN} onChange={(v) => set({ shown: v })} />
        </>
      }
      readouts={[
        { label: 'steps', value: shown ? String(shown.steps) : '—' },
        { label: '$W_1$ to the data', value: shown ? formatNumber(shown.distance) : '—' },
        {
          label: 'teacher $W_1$ at the same steps',
          value: shown ? formatNumber(TEACHER[TEACHER_STEPS.indexOf(shown.steps)] ?? 0) : '—',
        },
        ...jobReadouts(job),
      ]}
      caption="Left: 1-Wasserstein distance between 2,000 samples and a two-mode mixture, against the number of sampling steps. The teacher (blue) is deterministic DDIM with the mixture's exact denoiser; with few steps it collapses towards the mixture's mean. Each round of progressive distillation (orange) trains a student whose single DDIM step reproduces two steps of its teacher, starting from 16 teacher steps and halving to 8, 4, 2 and 1. The direct student (green) is trained in one round to map noise straight to the 16-step teacher's output. Right: the samples of the chosen sampler against the data density. Students with one or two steps are far better than the teacher with the same number of steps."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1} build={buildQuality} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildSamples} />
      </div>
    </FigureFrame>
  )
}

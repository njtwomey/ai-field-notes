import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { coxPredictSurvival } from 'omai-engine/survival'
import { contentStage } from '@/workers/stage'
import { type Scenario, trueSurvival } from '../_shared/cohorts'
import type { MapStudyInput, MapStudyResult, ModelScores } from '../_shared/chapter-map'
import { FOREST_GRID, forestHazard } from '../_shared/forest'

type Vec2 = [number, number]

const BOX: [number, number] = [-1, 1]
const NAMES = ['A', 'B']

const SCENARIOS: { value: Scenario; label: string }[] = [
  { value: 'proportional', label: 'proportional' },
  { value: 'crossing', label: 'crossing' },
  { value: 'u-shaped', label: 'U-shaped' },
  { value: 'interaction', label: 'interaction' },
]

const LAWS: Record<Scenario, string> = {
  proportional: 'Weibull shape 1.5 and log hazard ratio $x_1 + 0.5 x_2$, the Cox model with a linear predictor',
  crossing:
    'Weibull shape $\\exp(1.1 x_1)$ and log hazard ratio $0.8 x_2$, so $x_1$ changes the shape of the hazard and curves cross',
  'u-shaped': 'Weibull shape 1.5 and log hazard ratio $1.5 x_1^2 + 0.5 x_2$, so risk rises at both ends of $x_1$',
  interaction: 'Weibull shape 1.5 and log hazard ratio $1.5 x_1 x_2$, so neither feature has an effect on its own',
}

const triple = (a: ModelScores, b: ModelScores, c: ModelScores, key: keyof ModelScores) =>
  [a, b, c].map((s) => formatNumber(s[key], { digits: 3 })).join(' / ')

/**
 * The same simulated cohort through a linear Cox model and a random survival forest under four ways the features can
 * act on the hazard: survival curves of two draggable subjects against the truth, and test concordance and integrated
 * Brier score of both models and of the true curves.
 */
export function LinearOrFlexible() {
  const t = useTokens()
  const { values, set } = useParams({
    scenario: 'crossing' as Scenario,
    trees: 50,
    censoringRate: 0.05,
    n: 300,
    seed: 1,
  })
  const [subjects, setSubjects] = useState<Vec2[]>([
    [-0.7, 0.6],
    [0.7, 0.6],
  ])
  const input = useMemo(
    (): MapStudyInput => ({
      scenario: values.scenario,
      n: values.n,
      trees: values.trees,
      censoringRate: values.censoringRate,
      seed: values.seed,
    }),
    [values.scenario, values.n, values.trees, values.censoringRate, values.seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, MapStudyResult>({
        name: 'fitting Cox and the forest',
        module: 'survival-and-time-to-event-learning/map',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<MapStudyResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<MapStudyResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const r = finished ?? last
  const colours = useMemo(() => [t.tab0, t.tab1], [t])

  const curves = useMemo(
    () =>
      subjects.map((s) => ({
        forest: r ? forestHazard(r.forest, s).map((h) => Math.exp(-h)) : [],
        cox: r ? coxPredictSurvival(r.cox, s, FOREST_GRID) : [],
        truth: trueSurvival(values.scenario, s, FOREST_GRID),
      })),
    [r, subjects, values.scenario],
  )

  const buildFeatures = useCallback(
    (fig: Figure) => {
      const x = r?.train.x ?? []
      const ev = r?.train.event ?? []
      const seen = x.filter((_, i) => ev[i] === 1)
      const censored = x.filter((_, i) => ev[i] !== 1)
      return cartesian(
        [
          points([
            ...(seen.length > 0
              ? [
                  {
                    name: 'event seen',
                    x: seen.map((p) => p[0] ?? 0),
                    y: seen.map((p) => p[1] ?? 0),
                    colour: t.muted,
                    size: 4,
                  },
                ]
              : []),
            ...(censored.length > 0
              ? [
                  {
                    name: 'censored',
                    x: censored.map((p) => p[0] ?? 0),
                    y: censored.map((p) => p[1] ?? 0),
                    colour: t.muted,
                    size: 4,
                    symbol: 'cross',
                  },
                ]
              : []),
            {
              x: subjects.map((s) => s[0]),
              y: subjects.map((s) => s[1]),
              symbol: 'none',
              labels: NAMES,
              labelOffset: [10, -10],
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'feature $x_1$', limits: BOX },
          y: { label: 'feature $x_2$', limits: BOX },
        },
      )
    },
    [r, subjects, t],
  )

  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            curves.flatMap((c, k) => [
              ...(c.forest.length > 0
                ? [{ name: `${NAMES[k]}: forest`, x: FOREST_GRID, y: c.forest, colour: colours[k], width: 2.5 }]
                : []),
              ...(c.cox.length > 0
                ? [
                    {
                      name: `${NAMES[k]}: linear Cox`,
                      x: FOREST_GRID,
                      y: c.cox,
                      colour: colours[k],
                      dash: 'dashed' as const,
                      width: 1.5,
                    },
                  ]
                : []),
              {
                name: `${NAMES[k]}: truth`,
                x: FOREST_GRID,
                y: c.truth,
                colour: t.fg,
                dash: 'dotted' as const,
                width: 1,
              },
            ]),
          ),
        ],
        {
          figure: fig,
          x: { label: 'time $t$ (years)', limits: [0, 15] },
          y: { label: 'survival $S(t \\mid x)$', limits: [0, 1] },
        },
      ),
    [curves, colours, t],
  )

  const status =
    job.phase === 'running'
      ? ` (fitting… ${Math.round(100 * job.progress)}%)`
      : job.phase === 'error'
        ? ` (failed: ${String(job.error)})`
        : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One cohort, a linear model and a flexible one"
      caption={`${values.n} simulated subjects with two features uniform on $[-1, 1]$ (grey dots: event seen; crosses: censored). Event times are ${LAWS[values.scenario]}. Censoring is exponential at rate ${formatNumber(values.censoringRate, { digits: 2 })} per year and at 15 years. Drag the subjects A and B on the left. On the right, each subject's survival from a random survival forest (solid; ${values.trees} trees), from a linear Cox model fitted to the same data (dashed) and the truth (dotted). The readouts score both models and the true curves on a fresh test cohort of the same size: Harrell's C ranks subjects by their summed cumulative hazard over 0.5 to 10 years, and the integrated Brier score averages over the same years.${status}`}
      controls={
        <>
          <Choice
            label="how the features act"
            value={values.scenario}
            options={SCENARIOS}
            onChange={(v) => set({ scenario: v as Scenario })}
            width="auto"
          />
          <NumberField
            label="trees"
            value={values.trees}
            onChange={(v) => set({ trees: v })}
            min={5}
            max={300}
            integer
            ladder={[25, 50, 100, 200]}
          />
          <NumberField
            label="censoring rate"
            unit="per year"
            value={values.censoringRate}
            onChange={(v) => set({ censoringRate: v })}
            min={0}
            max={0.4}
            ladder={[0, 0.05, 0.1, 0.2, 0.4]}
          />
          <NumberField
            label="subjects"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={100}
            max={800}
            integer
            ladder={[150, 300, 600]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        {
          label: "test Harrell's C: Cox / forest / truth",
          value: r ? triple(r.scores.cox, r.scores.forest, r.scores.truth, 'concordance') : '…',
        },
        {
          label: 'test integrated Brier: Cox / forest / truth',
          value: r ? triple(r.scores.cox, r.scores.forest, r.scores.truth, 'ibs') : '…',
        },
        {
          label: 'Cox log hazard ratios (x₁, x₂)',
          value: r ? r.cox.beta.map((b) => formatNumber(b, { digits: 2 })).join(', ') : '…',
        },
        { label: 'censored (training)', value: r ? formatNumber(r.censored, { digits: 2 }) : '…' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[2fr_3fr]">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildFeatures}
          overlay={
            <DraggablePoints
              points={subjects}
              constrain={inBox(BOX, BOX)}
              onChange={(pts) => setSubjects(pts.map((p) => [p[0], p[1]] as Vec2))}
              colour={(i) => colours[i] ?? t.fg}
              labels={NAMES.map((n) => `subject ${n}`)}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={420 / 300} build={buildCurves} />
      </div>
    </FigureFrame>
  )
}

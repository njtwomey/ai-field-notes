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
import { trueSurvival } from '../_shared/cohorts'
import { FOREST_GRID, forestHazard, type ForestStudyInput, type ForestStudyResult } from '../_shared/forest'

type Vec2 = [number, number]

const BOX: [number, number] = [-1, 1]
const NAMES = ['A', 'B', 'C']
const MTRY = [
  { value: 1, label: '1 feature' },
  { value: 2, label: 'both features' },
]

/**
 * Survival curves of three draggable subjects from a random survival forest, a Cox model and the truth, on simulated
 * data whose first feature changes the shape of the hazard (curves of subjects with different x1 cross).
 */
export function ForestCurves() {
  const t = useTokens()
  const { values, set } = useParams({ trees: 100, minLeaf: 15, mtry: 2, n: 300, seed: 1 })
  const [subjects, setSubjects] = useState<Vec2[]>([
    [-0.8, 0],
    [0.8, 0],
    [0, 0.8],
  ])
  const input = useMemo(
    (): ForestStudyInput => ({
      n: values.n,
      trees: values.trees,
      minLeaf: values.minLeaf,
      mtry: values.mtry,
      seed: values.seed,
    }),
    [values.n, values.trees, values.minLeaf, values.mtry, values.seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, ForestStudyResult>({
        name: 'growing the forest',
        module: 'random-survival-forests/forest',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<ForestStudyResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<ForestStudyResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const r = finished ?? last
  const colours = useMemo(() => [t.tab0, t.tab1, t.tab2], [t])

  const curves = useMemo(
    () =>
      subjects.map((s) => ({
        forest: r ? forestHazard(r.forest, s).map((h) => Math.exp(-h)) : [],
        cox: r ? coxPredictSurvival(r.cox, s, FOREST_GRID) : [],
        truth: trueSurvival('crossing', s, FOREST_GRID),
      })),
    [r, subjects],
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
          x: { label: '$x_1$ (sets the hazard shape)', limits: BOX },
          y: { label: '$x_2$ (log hazard ratio $0.8 x_2$)', limits: BOX },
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
                      name: `${NAMES[k]}: Cox`,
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
      ? ` (growing… ${Math.round(100 * job.progress)}%)`
      : job.phase === 'error'
        ? ` (failed: ${String(job.error)})`
        : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A random survival forest on crossing hazards"
      caption={`${values.n} simulated subjects with two features uniform on $[-1, 1]$. Event times are Weibull with shape $\\exp(1.1 x_1)$ and log hazard ratio $0.8 x_2$, so subjects that differ in $x_1$ have survival curves that cross near 5 years and no proportional hazards model fits them. Drag the subjects A, B and C on the left. On the right, each subject's survival from the forest (solid; ${values.trees} trees, log-rank splits, Nelson–Aalen leaves), from a Cox model fitted to the same data (dashed) and the truth (dotted). The integrated Brier score is measured on a fresh test cohort of the same size.${status}`}
      controls={
        <>
          <NumberField
            label="trees"
            value={values.trees}
            onChange={(v) => set({ trees: v })}
            min={5}
            max={500}
            integer
            ladder={[25, 100, 300]}
          />
          <NumberField
            label="smallest child"
            value={values.minLeaf}
            onChange={(v) => set({ minLeaf: v })}
            min={2}
            max={80}
            integer
            ladder={[5, 15, 40]}
          />
          <Choice
            label="features per split"
            value={values.mtry}
            options={MTRY}
            onChange={(v) => set({ mtry: v })}
            width="auto"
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
          label: 'test integrated Brier: forest / Cox / truth',
          value: r
            ? `${formatNumber(r.ibs.forest, { digits: 3 })} / ${formatNumber(r.ibs.cox, { digits: 3 })} / ${formatNumber(r.ibs.truth, { digits: 3 })}`
            : '…',
        },
        { label: 'out-of-bag C (forest)', value: r ? formatNumber(r.oobConcordance, { digits: 3 }) : '…' },
        {
          label: 'Cox log hazard ratios (x₁, x₂)',
          value: r ? r.cox.beta.map((b) => formatNumber(b, { digits: 2 })).join(', ') : '…',
        },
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

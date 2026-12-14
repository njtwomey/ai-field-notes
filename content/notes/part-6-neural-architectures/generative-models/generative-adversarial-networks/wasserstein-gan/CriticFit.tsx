import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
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
import { contentStage } from '@/workers/stage'
import type { Constraint, CriticInput, CriticResult } from '../_shared/gan-runs'

const CONSTRAINTS: { value: Constraint; label: string }[] = [
  { value: 'gradient-penalty', label: 'gradient penalty (WGAN-GP)' },
  { value: 'spectral', label: 'spectral normalisation' },
  { value: 'none', label: 'no constraint' },
]
const BOX = 4
const snap = (v: number) => Number((Math.round(Math.min(BOX - 0.5, Math.max(-BOX + 0.5, v)) / 0.1) * 0.1).toFixed(1))

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** A WGAN critic fitted between the eight-Gaussian ring and a draggable Gaussian cloud, against the exact W1. */
export function CriticFit() {
  const t = useTokens()
  const { values, set } = useParams({
    constraint: 'gradient-penalty' as Constraint,
    cx: 1.5,
    cy: 0.5,
    steps: 400,
    seed: 0,
  })
  const stages = useMemo(() => {
    const input: CriticInput = {
      constraint: values.constraint,
      centre: [values.cx, values.cy],
      steps: values.steps,
      seed: values.seed,
    }
    return [
      contentStage<undefined, CriticResult>({
        name: 'fitting the critic',
        module: 'generative-adversarial-networks/_shared/gan-runs',
        fn: 'criticFit',
        input: () => input,
      }),
    ]
  }, [values])
  const job = useJob<CriticResult>({ stages, inputs: [values] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const last = run ? (run.estimate[run.estimate.length - 1] ?? 0) : undefined

  const field = useMemo(() => {
    if (!run) return null
    const v = run.field.flat()
    const half = Math.max(1e-9, ...v.map((f) => Math.abs(f)))
    return heatmap(run.field, {
      x: run.gridX,
      y: run.gridX,
      ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
      centre: 0,
      range: [-half, half],
      label: 'critic $f(x)$',
      opacity: 0.85,
    })
  }, [run, t.mode])

  const buildPlane = useCallback(
    (fig: Figure) => {
      const data = run?.data ?? []
      const fake = run?.fake ?? []
      return cartesian(
        [
          ...(field ? [field] : []),
          points(
            [
              { name: 'data', x: data.map((p) => p[0]!), y: data.map((p) => p[1]!), colour: t.tab0, size: 3 },
              { name: 'generated', x: fake.map((p) => p[0]!), y: fake.map((p) => p[1]!), colour: t.tab1, size: 3 },
            ].filter((s) => s.x.length > 0),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-BOX, BOX] },
          y: { label: '$x_2$', limits: [-BOX, BOX] },
        },
      )
    },
    [run, field, t],
  )
  const buildEstimate = useCallback(
    (fig: Figure) => {
      const at = run?.at ?? []
      const est = run?.estimate ?? []
      const exact = run?.exact ?? 0
      const top = Math.max(1, exact * 1.6, ...(values.constraint === 'none' ? [] : est))
      return cartesian(
        [
          lines([
            {
              name: 'critic estimate $\\mathbb{E} f(\\text{data}) - \\mathbb{E} f(\\text{generated})$',
              x: at,
              y: est.map((v) => Math.min(v, top)),
              colour: t.tab1,
            },
            ...(run
              ? [
                  {
                    name: 'exact $W_1$ (optimal transport)',
                    x: [0, values.steps],
                    y: [exact, exact],
                    colour: t.fg,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'critic step', limits: [0, Math.max(1, values.steps)] },
          y: { label: 'distance', limits: [Math.min(0, ...est), top] },
        },
      )
    },
    [run, values.steps, values.constraint, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The WGAN critic against the exact Wasserstein-1 distance"
      controls={
        <>
          <Choice
            label="Lipschitz constraint"
            value={values.constraint}
            options={CONSTRAINTS}
            onChange={(v) => set({ constraint: v })}
            width="auto"
          />
          <NumberField
            label="critic steps"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={20}
            max={2000}
            step={1}
            integer
            ladder={[100, 400, 1000]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'critic estimate', value: last === undefined ? '—' : formatNumber(last) },
        { label: 'exact $W_1$', value: run ? formatNumber(run.exact) : '—' },
        { label: '$W_1$ between two real samples', value: run ? formatNumber(run.floor) : '—' },
        { label: 'mean $|\\nabla f|$ at generated points', value: run ? formatNumber(run.slope) : '—' },
        ...(job.phase === 'running' ? [{ label: 'fitting', value: `${Math.round(100 * job.progress)}%` }] : []),
        ...(job.phase === 'error' ? [{ label: 'error', value: String(job.error) }] : []),
      ]}
      caption="A critic (two hidden layers of 32 units) is trained with Adam on the WGAN objective to separate 400 points of the eight-Gaussian ring (blue) from 400 points of a Gaussian cloud (orange) whose centre can be dragged; the generator is held fixed. Left: the critic over the plane, rising towards the data. Right: the critic's estimate of $W_1$ on 100 + 100 of the points during training (orange), against the exact $W_1$ between the same points from optimal transport (ink, dashed). With the gradient penalty the estimate settles near $W_1$ (a soft constraint lets it rise a little above) and the critic's slope at the generated points is close to 1. Spectral normalisation keeps the critic 1-Lipschitz but lower than the best such function, so it underestimates. Without a constraint the estimate grows without bound."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildPlane}
          overlay={
            <DraggablePoints
              points={[[values.cx, values.cy]]}
              constrain={inBox([-BOX + 0.5, BOX - 0.5], [-BOX + 0.5, BOX - 0.5])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ cx: snap(p[0]), cy: snap(p[1]) })
              }}
              colour={t.tab1}
              labels={['centre of the generated cloud']}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildEstimate} />
      </div>
    </FigureFrame>
  )
}

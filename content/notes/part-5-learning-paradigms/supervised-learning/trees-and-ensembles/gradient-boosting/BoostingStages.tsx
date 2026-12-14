import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { GRID, M_MAX, N_TRAIN, NOISE, sample, type StagesInput, type StagesResult, truth } from './stages.stage'

const X_RANGE: [number, number] = [0, 10]
const Y_RANGE: [number, number] = [-2.2, 2.2]

const DEPTHS = [
  { value: '1', label: 'stumps' },
  { value: '2', label: 'depth 2' },
  { value: '3', label: 'depth 3' },
] as const
type Depth = (typeof DEPTHS)[number]['value']

/** Gradient boosting with squared loss: each stage fits a small tree to the residuals and adds a shrunken copy. */
export function BoostingStages() {
  const t = useTokens()
  const { values, set } = useParams({ stage: 20, rate: 0.1, depth: '2' as Depth })
  const { stage, rate, depth } = values

  const train = useMemo(() => sample(N_TRAIN, 11), [])
  const input = useMemo((): StagesInput => ({ rate, depth: Number(depth) }), [rate, depth])
  const stages = useMemo(
    () => [
      contentStage<undefined, StagesResult>({
        name: 'boosting',
        module: 'gradient-boosting/stages',
        fn: 'boost',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<StagesResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<StagesResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const fit: StagesResult = finished ?? last ?? { grid: [], trainLoss: [], testLoss: [], stages: [] }
  const curve = fit.grid[stage] ?? []

  const best = fit.testLoss.length ? fit.testLoss.indexOf(Math.min(...fit.testLoss)) : 0

  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'training data', x: train.x, y: train.y, colour: t.muted, opacity: 0.7 }]),
          lines([
            {
              name: 'true function',
              x: GRID,
              y: GRID.map(truth),
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: `model after ${stage} stages`, x: curve.length ? GRID : [], y: curve, colour: t.tab0, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: X_RANGE }, y: { label: '$y$', limits: Y_RANGE } },
      ),
    [train, curve, stage, t],
  )
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'training MSE', x: fit.stages, y: fit.trainLoss, colour: t.tab0, width: 2 },
            { name: 'test MSE', x: fit.stages, y: fit.testLoss, colour: t.tab1, width: 2 },
            {
              name: 'noise variance',
              x: [0, M_MAX],
              y: [NOISE ** 2, NOISE ** 2],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'stage $m$', limits: [0, M_MAX] },
          y: { label: 'mean squared error', limits: [0, 0.6] },
        },
      ),
    [fit, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gradient boosting, stage by stage"
      caption="Left: eighty noisy points (grey) from the dashed grey curve and the model after the chosen number of stages (blue). The model starts at the mean of $y$. Each stage fits a small regression tree to the current residuals and adds it, multiplied by the learning rate $\nu$. Right: training (blue) and test (orange) mean squared error against the number of stages, with the noise variance 0.09 (dashed grey) as the floor for test error. Training error keeps falling. Test error falls to a minimum well above the noise floor, because 80 points cannot pin the curve down, then rises as later trees fit noise. A smaller learning rate needs proportionally more stages and flattens the test curve around its minimum, so the exact number of stages matters less. Deeper trees reach the minimum in fewer stages. Drag the stage line or use the slider."
      controls={
        <>
          <NumberField
            label="stages $M$"
            value={stage}
            onChange={(v) => set({ stage: v })}
            min={0}
            max={M_MAX}
            step={1}
            integer
          />
          <NumberField
            label="learning rate $\nu$"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.01}
            max={1}
            step={0.01}
            ladder={[0.01, 0.05, 0.1, 0.3, 1]}
          />
          <Choice label="trees" value={depth} options={DEPTHS} onChange={(v) => set({ depth: v })} />
        </>
      }
      readouts={[
        { label: 'training MSE', value: fit.trainLoss.length ? formatNumber(fit.trainLoss[stage]) : '…' },
        { label: 'test MSE', value: fit.testLoss.length ? formatNumber(fit.testLoss[stage]) : '…' },
        {
          label: 'best stage (test)',
          value: fit.testLoss.length ? `${best} (${formatNumber(fit.testLoss[best])})` : '…',
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 320} narrowAspect={1.2} build={buildFit} />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 320}
          narrowAspect={1.2}
          build={buildLoss}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={stage}
              onChange={(v) => set({ stage: Math.round(v) })}
              min={0}
              max={M_MAX}
              step={1}
              label="stage"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

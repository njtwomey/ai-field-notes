import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { logspace, toFlat } from 'omai-engine/tensor'
import {
  excessRisk,
  independentSlopes,
  remlSharing,
  sharingTasks,
  softSharingSlopes,
  TASKS,
} from '../_shared/soft-sharing'

const LAMBDAS = toFlat(logspace(-2, 3, 61))
const TASK_INDEX = Array.from({ length: TASKS }, (_, t) => t + 1)
const POOLED = 1e6

/**
 * Soft parameter sharing on eight one-feature regression tasks: each task's slope is pulled towards the shared slope
 * as the sharing strength λ₁ grows, and the average excess risk is smallest in between (soft-sharing.ts: engine
 * multiTaskRidge for the path, engine mixedModel for the empirical-Bayes λ₁).
 */
export function SoftSharing() {
  const t = useTokens()
  const { values, set } = useParams({ n: 5, lambda: 1, draw: 1 })
  const { n, lambda, draw } = values

  const data = useMemo(() => sharingTasks(draw, n), [draw, n])
  const study = useMemo(() => {
    const independent = independentSlopes(data)
    const pooled = softSharingSlopes(data, POOLED)
    const reml = remlSharing(data)
    return {
      independent,
      pooled: pooled[0] ?? 0,
      reml,
      remlRisk: excessRisk(reml.slopes, data.w),
      path: LAMBDAS.map((l) => excessRisk(softSharingSlopes(data, l), data.w)),
      independentRisk: excessRisk(independent, data.w),
      pooledRisk: excessRisk(pooled, data.w),
    }
  }, [data])
  const shared = useMemo(() => softSharingSlopes(data, lambda), [data, lambda])
  const risk = excessRisk(shared, data.w)

  const buildSlopes = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...TASK_INDEX.map((k, i) => ({
              x: [k, k],
              y: [study.independent[i] ?? 0, shared[i] ?? 0],
              colour: t.muted,
              width: 1,
            })),
            {
              name: 'pooled slope ($\\lambda_1 \\to \\infty$)',
              x: [0.5, TASKS + 0.5],
              y: [study.pooled, study.pooled],
              colour: t.muted,
              width: 1,
              dash: 'dashed' as const,
            },
          ]),
          points([
            { name: 'true slope', x: TASK_INDEX, y: data.w, colour: t.fg, symbol: 'diamond', size: 10 },
            { name: 'each task alone', x: TASK_INDEX, y: study.independent, colour: t.tab1, size: 8 },
            { name: 'soft sharing at $\\lambda_1$', x: TASK_INDEX, y: shared, colour: t.tab0, size: 8 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'task', limits: [0.5, TASKS + 0.5] },
          y: { label: 'slope', limits: [-1.5, 3.5] },
        },
      ),
    [study, shared, data, t],
  )

  const top = Math.max(study.independentRisk, study.pooledRisk, ...study.path) * 1.1
  const buildRisk = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'soft sharing', x: LAMBDAS, y: study.path, colour: t.tab0, width: 2 },
            {
              name: 'each task alone',
              x: [LAMBDAS[0] ?? 0.01, LAMBDAS[LAMBDAS.length - 1] ?? 1000],
              y: [study.independentRisk, study.independentRisk],
              colour: t.tab1,
              width: 1,
              dash: 'dashed' as const,
            },
            {
              name: 'empirical-Bayes $\\lambda_1$ (REML)',
              x: [Math.min(1000, study.reml.lambda), Math.min(1000, study.reml.lambda)],
              y: [0, top],
              colour: t.fg,
              width: 1,
              dash: 'dashed' as const,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'sharing strength $\\lambda_1$', scale: 'log', limits: [0.01, 1000] },
          y: { label: 'mean excess risk over tasks', limits: [0, top] },
        },
      ),
    [study, top, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Soft sharing shrinks each task towards the shared slope"
      caption="Eight regression tasks $y = w_t x$ + noise (noise standard deviation 1), with true slopes $w_t$ drawn around 1 with standard deviation 0.5 (ink diamonds) and $n$ examples each. Left: each task fitted alone (orange, by least squares) and with the soft-sharing penalty $\lambda_1 \sum_t (w_t - w_0)^2$ (blue); the grey segments show how far each estimate is pulled towards the shared slope, and the dashed grey line is the pooled slope. Right: the average excess risk $(\hat{w}_t - w_t)^2$ over the tasks against $\lambda_1$, for soft sharing (blue) and each task alone (dashed orange). Small $\lambda_1$ leaves the tasks independent, large $\lambda_1$ forces one pooled slope, and the risk is lowest in between. The dashed ink line is $\lambda_1 = \hat{\sigma}^2/\hat{\psi}$ estimated by a mixed model (restricted maximum likelihood), the empirical-Bayes choice; the hierarchical prior would set it to $\sigma^2/\tau^2 = 4$. Drag the line to set $\lambda_1$."
      controls={
        <>
          <NumberField
            label="examples per task $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={2}
            max={50}
            step={1}
            integer
            ladder={[3, 5, 20]}
          />
          <NumberField
            label="sharing strength $\lambda_1$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0.01}
            max={1000}
            step={0.01}
            ladder={[0.1, 1, 4, 100]}
          />
          <NumberField
            label="task draw"
            value={draw}
            onChange={(v) => set({ draw: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'excess risk at $\\lambda_1$', value: formatNumber(risk) },
        { label: 'excess risk, each task alone', value: formatNumber(study.independentRisk) },
        { label: 'excess risk, one pooled slope', value: formatNumber(study.pooledRisk) },
        {
          label: 'REML $\\lambda_1$ and its excess risk',
          value: `${formatNumber(study.reml.lambda)}, ${formatNumber(study.remlRisk)}`,
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 300} narrowAspect={1.2} build={buildSlopes} />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 300}
          narrowAspect={1.2}
          build={buildRisk}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={lambda}
              onChange={(v) => set({ lambda: Number(Math.min(1000, Math.max(0.01, v)).toPrecision(3)) })}
              min={0.01}
              max={1000}
              label="$\lambda_1$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

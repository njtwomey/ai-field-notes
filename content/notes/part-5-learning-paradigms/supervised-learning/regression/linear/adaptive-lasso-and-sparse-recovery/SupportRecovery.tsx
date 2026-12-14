import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { Recovery, RecoveryInput } from '../_shared/adaptiveLasso'

const NONE: Recovery = { rhos: [], lasso: [], adaptive: [] }

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * How often the lasso and the adaptive lasso paths contain the true support, against the correlation of a decoy
 * feature with the two true ones. The irrepresentable condition fails at ρ = 0.5.
 */
export function SupportRecovery() {
  const t = useTokens()
  const { values, set } = useParams({ n: 100, noise: 1, reps: 50 })
  const stages = useMemo(() => {
    const input: RecoveryInput = { ...values, seed: 0 }
    return [
      contentStage<undefined, Recovery>({
        name: 'fitting lasso paths',
        module: 'adaptive-lasso-and-sparse-recovery/recovery',
        fn: 'recovery',
        input: () => input,
      }),
    ]
  }, [values])
  const job = useJob<Recovery>({ stages, inputs: [values] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  const stale = job.phase === 'running'

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'irrepresentable condition fails ($2\\rho = 1$)',
              x: [0.5, 0.5],
              y: [0, 1],
              colour: t.muted,
              dash: 'dashed',
            },
            { name: 'lasso', x: result.rhos, y: result.lasso, colour: t.tab0, opacity: stale ? 0.4 : 1 },
            {
              name: 'adaptive lasso ($\\nu = 1$)',
              x: result.rhos,
              y: result.adaptive,
              colour: t.tab1,
              opacity: stale ? 0.4 : 1,
            },
          ]),
          ...(result.rhos.length
            ? [
                points([
                  { x: result.rhos, y: result.lasso, colour: t.tab0, size: 5 },
                  { x: result.rhos, y: result.adaptive, colour: t.tab1, size: 5 },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'correlation $\\rho$ of the decoy with each true feature', limits: [0, 0.7] },
          y: { label: 'share of draws recovering $\\{x_1, x_2\\}$', limits: [0, 1.02] },
        },
      ),
    [result, stale, t],
  )

  const at = (series: number[], rho: number) => {
    const k = result.rhos.findIndex((r) => Math.abs(r - rho) < 1e-9)
    return k < 0 ? '…' : formatNumber(series[k])
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="When the lasso finds the right features"
      caption={`Eight features: $y = x_1 + x_2 + \\sigma\\epsilon$, five independent noise features, and a decoy $x_3$ with correlation $\\rho$ with each of $x_1$ and $x_2$. For each $\\rho$, ${values.reps} data sets are drawn and the whole LARS–lasso path is computed; a draw counts as a recovery when some point of the path selects exactly $\\{x_1, x_2\\}$. The irrepresentable condition $|\\rho + \\rho| < 1$ fails at $\\rho = 0.5$ (dashed grey line). Beyond it the decoy correlates with $y$ more than either true feature, enters the lasso path first, and on most draws is still in the model when $x_1$ and $x_2$ have entered; the lasso's recovery rate (blue) falls towards zero. The adaptive lasso (orange), which reweights the penalty by the least-squares estimates, keeps recovering the support until the decoy is almost a combination of $x_1$ and $x_2$.`}
      controls={
        <>
          <NumberField
            label="rows $n$"
            integer
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={1000}
            step={1}
            ladder={[50, 100, 200, 500, 1000]}
          />
          <NumberField
            label="noise $\sigma$"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0.1}
            max={3}
            step={0.1}
          />
          <NumberField
            label="draws per $\rho$"
            integer
            value={values.reps}
            onChange={(v) => set({ reps: v })}
            min={10}
            max={200}
            step={10}
            ladder={[20, 50, 100, 200]}
          />
        </>
      }
      readouts={[
        { label: 'lasso at ρ = 0.4', value: at(result.lasso, 0.4) },
        { label: 'lasso at ρ = 0.6', value: at(result.lasso, 0.6) },
        { label: 'adaptive at ρ = 0.6', value: at(result.adaptive, 0.6) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

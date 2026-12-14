import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { criteriaAt, fitAt, splineProblem } from '../_shared/smoothing-selection'

const N = 100
const K = 20
const LOG_LAMBDAS = toFlat(linspace(-8, 1, 37))
const GRID = toFlat(linspace(0, 1, 101))
const truth = (x: number) => Math.sin(2 * Math.PI * x)

/** Rescale a criterion to [0, 1] over the grid so that the criteria share one axis. */
const unit = (v: number[]) => {
  const lo = Math.min(...v)
  const hi = Math.max(...v)
  return v.map((x) => (x - lo) / (hi - lo || 1))
}
const argmin = (v: number[]) => LOG_LAMBDAS[v.indexOf(Math.min(...v))]

export function SmoothingSelection() {
  const { values, set } = useParams({ logLambda: -3, noise: 0.3, gamma: 1, seed: 5 })
  const tk = useTokens()

  const data = useMemo(() => {
    const r = new Generator(keyFromPath(0, values.seed))
    const x = Array.from({ length: N }, () => item(r.uniform([])))
    const eps = Array.from({ length: N }, () => item(r.normal([])))
    return { x, y: x.map((xi, i) => truth(xi) + values.noise * eps[i]) }
  }, [values.seed, values.noise])
  const problem = useMemo(() => splineProblem(data.x, data.y, K), [data])

  // GCV, REML and exact leave-one-out CV over the λ grid, one penalised solve per λ.
  const curves = useMemo(() => {
    const c = LOG_LAMBDAS.map((lg) => criteriaAt(problem, lg, values.gamma))
    const gcv = c.map((v) => v.gcv)
    const reml = c.map((v) => v.reml)
    const cv = c.map((v) => v.cv)
    return {
      gcv: unit(gcv),
      reml: unit(reml),
      cv: unit(cv),
      gcvBest: argmin(gcv),
      remlBest: argmin(reml),
      cvBest: argmin(cv),
    }
  }, [problem, values.gamma])

  const fit = useMemo(() => fitAt(problem, values.logLambda, GRID), [problem, values.logLambda])

  const buildCriteria = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'leave-one-out CV', x: LOG_LAMBDAS, y: curves.cv, colour: tk.muted, dash: 'dashed' },
            { name: 'GCV', x: LOG_LAMBDAS, y: curves.gcv, colour: tk.tab0 },
            { name: 'REML', x: LOG_LAMBDAS, y: curves.reml, colour: tk.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'log₁₀ λ', limits: [-8, 1] },
          y: { label: 'criterion (rescaled)', limits: [0, 1] },
        },
      ),
    [curves, tk],
  )
  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data', x: data.x, y: data.y, colour: tk.muted }]),
          lines([
            { name: 'true curve', x: GRID, y: GRID.map(truth), colour: tk.tab2, dash: 'dashed' },
            { name: 'fit at chosen λ', x: GRID, y: fit.curve, colour: tk.tab3 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 1] }, y: { label: 'y', limits: [-3, 3] } },
      ),
    [data, fit, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Choosing λ by GCV and REML"
      caption="A cubic regression spline with 20 basis functions and the penalty $\lambda \int f''(x)^2 \, dx$, fitted to 100 noisy points. The left panel plots three criteria against $\log_{10} \lambda$, each rescaled to run from 0 at its minimum to 1: exact leave-one-out cross-validation, GCV and REML. Drag the vertical line to fit at any $\lambda$. Draw new samples with the seed: the GCV choice jumps around more than the REML choice, and on some samples (seeds 17 and 29) lands on a much smaller $\lambda$ whose fit follows the noise. Raising $\gamma$ above 1 counts each effective degree of freedom $\gamma$ times in GCV and moves its choice towards smoother fits."
      controls={
        <>
          <NumberField
            label="log₁₀ λ"
            value={values.logLambda}
            onChange={(v) => set({ logLambda: v })}
            min={-8}
            max={1}
            step={0.05}
            format={(v) => v.toFixed(2)}
          />
          <NumberField
            label="noise σ"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0.05}
            max={1.5}
            step={0.05}
          />
          <NumberField
            label="GCV γ"
            value={values.gamma}
            onChange={(v) => set({ gamma: v })}
            min={1}
            max={2}
            step={0.1}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} integer />
        </>
      }
      readouts={[
        { label: 'effective df', value: formatNumber(fit.edf) },
        { label: 'GCV best log₁₀ λ', value: curves.gcvBest.toFixed(2) },
        { label: 'REML best log₁₀ λ', value: curves.remlBest.toFixed(2) },
        { label: 'CV best log₁₀ λ', value: curves.cvBest.toFixed(2) },
      ]}
    >
      <div className="grid gap-2 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 260}
          build={buildCriteria}
          overlay={
            <DraggableLine
              colour={tk.tab4}
              axis="x"
              value={values.logLambda}
              onChange={(v) => set({ logLambda: v })}
              min={-8}
              max={1}
              step={0.05}
              label="λ"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 260} build={buildFit} />
      </div>
    </FigureFrame>
  )
}

import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { dirichlet, Generator } from 'omai-engine/random'
import { pearson } from 'omai-engine/stats'
import { softmax, toArray } from 'omai-engine/tensor'

const K = 5
const SAMPLES = 400

/** Topic proportions for five topics under a symmetric Dirichlet and under a logistic normal. */
export function CorrelatedProportions() {
  const { values: state, set } = useParams({ alpha: 0.5, rho: 0.8, scale: 1 })
  const { alpha, rho, scale } = state
  const tk = useTokens()

  const dir = useMemo(() => {
    const r = new Generator(10)
    const concentration = new Array<number>(K).fill(alpha)
    return toArray(dirichlet(r.nextKey(), concentration, SAMPLES)) as number[][]
  }, [alpha])
  const logn = useMemo(() => {
    const e = toArray(new Generator(6).normal([SAMPLES, K])) as number[][]
    // η ~ N(0, s²Σ) with unit variances and correlation ρ between topics 1 and 2 only, via a 2 × 2 Cholesky factor.
    const eta = e.map((row) => {
      const v = row.map((u) => scale * u)
      v[1] = scale * (rho * row[0] + Math.sqrt(1 - rho * rho) * row[1])
      return v
    })
    return toArray(softmax(eta, -1)) as number[][]
  }, [rho, scale])

  const dirPoints = useMemo(() => ({ x: dir.map((t) => t[0]), y: dir.map((t) => t[1]) }), [dir])
  const lognPoints = useMemo(() => ({ x: logn.map((t) => t[0]), y: logn.map((t) => t[1]) }), [logn])
  const corrDir = pearson(dirPoints.x, dirPoints.y).statistic
  const corrLogn = pearson(lognPoints.x, lognPoints.y).statistic

  const buildDir = useCallback(
    (fig: Figure) =>
      cartesian([points([{ name: 'Dirichlet', ...dirPoints, colour: tk.tab0 }])], {
        figure: fig,
        x: { label: '$\\theta_1$ (Dirichlet)', limits: [0, 1] },
        y: { label: '$\\theta_2$', limits: [0, 1] },
      }),
    [dirPoints, tk],
  )
  const buildLogn = useCallback(
    (fig: Figure) =>
      cartesian([points([{ name: 'logistic normal', ...lognPoints, colour: tk.tab1 }])], {
        figure: fig,
        x: { label: '$\\theta_1$ (logistic normal)', limits: [0, 1] },
        y: { label: '$\\theta_2$', limits: [0, 1] },
      }),
    [lognPoints, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Topic correlations: Dirichlet against logistic normal"
      controls={
        <>
          <NumberField
            label="Dirichlet $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.1}
            max={3}
            step={0.05}
          />
          <NumberField
            label="logistic-normal correlation $\rho$"
            value={rho}
            onChange={(v) => set({ rho: v })}
            min={-0.95}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="logistic-normal scale $s$"
            value={scale}
            onChange={(v) => set({ scale: v })}
            min={0.2}
            max={2.5}
            step={0.1}
          />
        </>
      }
      caption="Each point is the topic proportions of one simulated document with five topics, plotted as the share of topic 1 against the share of topic 2. Left: a symmetric Dirichlet, as in LDA (blue). Whatever $\alpha$ is, the correlation between two proportions stays at $-1/(K - 1) = -0.25$: the concentration changes how spread the points are, never how the topics co-occur. Right: the logistic normal of the correlated topic model (orange), with correlation $\rho$ between the log-weights of topics 1 and 2. Positive $\rho$ makes documents that use topic 1 also use topic 2, which the Dirichlet cannot express."
      readouts={[
        { label: 'corr($\\theta_1$, $\\theta_2$), Dirichlet', value: formatNumber(corrDir) },
        { label: 'theory −1/(K − 1)', value: '−0.25' },
        { label: 'corr($\\theta_1$, $\\theta_2$), logistic normal', value: formatNumber(corrLogn) },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildDir} />
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildLogn} />
      </div>
    </FigureFrame>
  )
}

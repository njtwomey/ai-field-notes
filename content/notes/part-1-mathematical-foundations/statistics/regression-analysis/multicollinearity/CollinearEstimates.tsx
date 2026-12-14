import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, SeedInput, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { lstsq } from 'omai-engine/numerics/linalg'
import { item, std, toFlat } from 'omai-engine/tensor'

const REPS = 300
const BETA: [number, number] = [1, 1]
const RANGE: [number, number] = [-1.5, 3.5]

/**
 * Repeated samples from y = x₁ + x₂ + ε with corr(x₁, x₂) = ρ. Each point is one sample's least-squares estimate
 * (β̂₁, β̂₂). Correlated predictors stretch the cloud along β₁ + β₂ = const: the sum is well determined, the split is not.
 */
export function CollinearEstimates() {
  const tokens = useTokens()
  const { values, set } = useParams({ rho: 0.9, n: 50, seed: 1 })

  const r = useMemo(() => {
    const g = new Generator(keyFromPath(0, values.seed))
    const b1: number[] = []
    const b2: number[] = []
    const c = Math.sqrt(1 - values.rho * values.rho)
    for (let rep = 0; rep < REPS; rep++) {
      const rows: number[][] = []
      const y: number[] = []
      for (let i = 0; i < values.n; i++) {
        const a = item(g.normal([]))
        const b = values.rho * a + c * item(g.normal([]))
        rows.push([a, b, 1])
        y.push(BETA[0] * a + BETA[1] * b + item(g.normal([])))
      }
      // The least-squares fit of y on x₁, x₂ and an intercept.
      const [e1 = NaN, e2 = NaN] = toFlat(lstsq(rows, y))
      b1.push(e1)
      b2.push(e2)
    }
    const sd = (xs: number[]) => item(std(xs, undefined, { ddof: 1 }))
    const sums = b1.map((v, i) => v + (b2[i] ?? 0))
    return { b1, b2, sd1: sd(b1), sdSum: sd(sums), vif: 1 / (1 - values.rho * values.rho) }
  }, [values.rho, values.n, values.seed])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'estimates (β̂₁, β̂₂)', x: r.b1, y: r.b2, colour: tokens.tab0, size: 5 },
            { name: 'true (β₁, β₂)', x: [BETA[0]], y: [BETA[1]], colour: tokens.fg, size: 9 },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'β̂₁', limits: RANGE }, y: { label: 'β̂₂', limits: RANGE } },
      ),
    [r, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Correlated predictors make coefficients unstable"
      caption="Each dot is the least-squares estimate from one of 300 independent samples of size $n$, with true coefficients $(1, 1)$ (ink). As the correlation $\rho$ between the two predictors grows, the cloud stretches along the line $\hat\beta_1 + \hat\beta_2 = 2$: the data determine the sum of the coefficients well and their split poorly. The standard deviation of each coefficient grows like $\sqrt{\mathrm{VIF}} = 1/\sqrt{1 - \rho^2}$."
      controls={
        <>
          <NumberField
            label="correlation ρ of x₁ and x₂"
            value={values.rho}
            onChange={(v) => set({ rho: v })}
            min={-0.99}
            max={0.99}
            step={0.01}
          />
          <NumberField
            label="sample size n"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={200}
            step={10}
            integer
          />
          <SeedInput value={values.seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: 'VIF = 1/(1 − ρ²)', value: formatNumber(r.vif) },
        { label: 'sd of β̂₁', value: formatNumber(r.sd1) },
        { label: 'sd of β̂₁ + β̂₂', value: formatNumber(r.sdSum) },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}

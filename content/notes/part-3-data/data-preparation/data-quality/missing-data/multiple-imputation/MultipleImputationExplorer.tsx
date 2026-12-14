import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { mean, variance } from 'omai-engine/stats'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

export function MultipleImputationExplorer() {
  const { values, set } = useParams({ M: 5, missingRate: 0.35, seed: 3 })

  const results = useMemo(() => {
    const rng = new Generator(keyFromPath(0, values.seed))
    const M = values.M
    const p = values.missingRate

    const TRUE_Q = 2.0
    // Within-imputation sampling variance scales with sample size and missing rate
    // With N = 200, base variance sigma^2 / N ~ 0.04
    const baseU = 0.04 * (1 + 0.5 * p)
    // Between-imputation variance B scales with missing fraction p
    const betweenStd = Math.sqrt(0.06 * p)

    const qEstimates: number[] = []
    const uEstimates: number[] = []

    for (let m = 0; m < M; m++) {
      // Each imputation samples from posterior distribution of missing data
      // Each imputation samples from posterior distribution of missing data
      const q_m = TRUE_Q + item(rng.normal([], 0, betweenStd)) + item(rng.normal([], 0, Math.sqrt(baseU) * 0.4))
      const u_m = Math.max(0.01, baseU + item(rng.normal([], 0, 0.005)))
      qEstimates.push(q_m)
      uEstimates.push(u_m)
    }

    // Rubin's rules
    const qBar = mean(qEstimates)
    const uBar = mean(uEstimates)

    const B = M > 1 ? variance(qEstimates, { ddof: 1 }) : 0
    const totalT = uBar + (1 + 1 / M) * B
    const seTotal = Math.sqrt(totalT)
    const seWithin = Math.sqrt(uBar)
    const seBetween = Math.sqrt((1 + 1 / M) * B)

    // Fraction of missing information (FMI)
    const fmi = totalT > 1e-6 ? ((1 + 1 / M) * B) / totalT : 0
    const relativeIncreaseVar = uBar > 1e-6 ? ((1 + 1 / M) * B) / uBar : 0

    // Coordinates for individual imputations m = 1..M
    const impX: number[] = []
    const impY: number[] = []
    const impSegments: { from: readonly [number, number]; to: readonly [number, number] }[] = []

    for (let m = 0; m < M; m++) {
      const x = m + 1
      const y = qEstimates[m]
      const halfCi = 1.96 * Math.sqrt(uEstimates[m])
      impX.push(x)
      impY.push(y)
      impSegments.push({
        from: [x, y - halfCi],
        to: [x, y + halfCi],
      })
    }

    // Pooled estimate plotted at x = M + 1.5
    const pooledX = [M + 1.5]
    const pooledY = [qBar]
    const pooledSegments: { from: readonly [number, number]; to: readonly [number, number] }[] = [
      {
        from: [M + 1.5, qBar - 1.96 * seTotal],
        to: [M + 1.5, qBar + 1.96 * seTotal],
      },
    ]

    return {
      qBar,
      uBar,
      B,
      totalT,
      seTotal,
      seWithin,
      seBetween,
      fmi,
      relativeIncreaseVar,
      impX,
      impY,
      impSegments,
      pooledX,
      pooledY,
      pooledSegments,
      maxX: M + 2.5,
    }
  }, [values.M, values.missingRate, values.seed])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'individual within-imputation 95% CIs',
              x: results.impSegments.flatMap((s) => [s.from[0], s.to[0], NaN]),
              y: results.impSegments.flatMap((s) => [s.from[1], s.to[1], NaN]),
              colour: t.tab1,
              width: 2,
            },
            {
              name: 'Rubin pooled 95% CI (incorporating between-imputation variance B)',
              x: results.pooledSegments.flatMap((s) => [s.from[0], s.to[0], NaN]),
              y: results.pooledSegments.flatMap((s) => [s.from[1], s.to[1], NaN]),
              colour: t.tab0,
              width: 3.5,
            },
          ]),
          points([
            {
              name: 'imputation point estimates $\\hat{Q}^{(m)}$',
              x: results.impX,
              y: results.impY,
              colour: t.tab1,
              size: 5,
            },
            {
              name: 'pooled point estimate $\\bar{Q}$',
              x: results.pooledX,
              y: results.pooledY,
              colour: t.tab0,
              size: 7,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Individual imputation estimates vs Rubin pooled inference',
          x: { label: 'imputation dataset $m$ ($1, \\dots, M$) and pooled estimate', limits: [0.5, results.maxX] },
          y: { label: 'parameter estimate $\\hat{Q}$ (with 95% CI)', limits: [1.0, 3.0] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Rubin's pooling rules and total variance decomposition"
      caption="The estimates $\hat{Q}^{(m)}$ from $M$ imputed datasets, each with its 95% confidence interval from the within-imputation variance alone (orange), and the pooled estimate $\bar{Q}$ with Rubin's interval (blue, at the right). Rubin's rules add the between-imputation variance $(1 + 1/M)B$ to the mean within-imputation variance $\bar{U}$, so the pooled interval carries the uncertainty that the missing data add; a single imputation's interval leaves it out. The estimates are illustrative draws around a true value of 2, with a spread between imputations that grows with the missingness fraction."
      controls={
        <>
          <NumberField
            label="imputations $M$"
            value={values.M}
            onChange={(v) => set({ M: v })}
            min={2}
            max={15}
            integer
          />
          <NumberField
            label="missingness fraction"
            value={values.missingRate}
            onChange={(v) => set({ missingRate: v })}
            min={0.1}
            max={0.6}
            step={0.05}
          />
          <NumberField
            label="random seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            integer
          />
        </>
      }
      readouts={[
        { label: 'pooled estimate $\\bar{Q}$', value: results.qBar.toFixed(3) },
        { label: 'total SE $\\sqrt{T}$', value: results.seTotal.toFixed(3) },
        { label: 'within SE $\\sqrt{\\bar{U}}$', value: results.seWithin.toFixed(3) },
        { label: 'between SE $\\sqrt{(1 + 1/M)B}$', value: results.seBetween.toFixed(3) },
        { label: 'missing info (FMI)', value: `${(results.fmi * 100).toFixed(1)}%` },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}

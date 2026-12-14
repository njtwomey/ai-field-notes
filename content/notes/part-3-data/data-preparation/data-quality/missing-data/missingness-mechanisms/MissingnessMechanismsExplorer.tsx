import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { linearModel } from 'omai-engine/linear'
import { mean } from 'omai-engine/stats'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const SAMPLE_SIZE = 160

type Mechanism = 'mcar' | 'mar' | 'mnar'

const MECHANISM_OPTIONS: { value: Mechanism; label: string }[] = [
  { value: 'mcar', label: 'MCAR (independent coin flip)' },
  { value: 'mar', label: 'MAR (missingness depends on $X$)' },
  { value: 'mnar', label: 'MNAR (missingness depends on $Y$)' },
]

export function MissingnessMechanismsExplorer() {
  const { values, set } = useParams({ mechanism: 'mcar' as Mechanism, missingRate: 0.4, seed: 3 })

  const data = useMemo(() => {
    const rng = new Generator(keyFromPath(0, values.seed))
    const xs: number[] = []
    const ys: number[] = []

    // Generate bivariate normal data: X ~ N(0, 1), Y = 0.75 * X + eps, eps ~ N(0, 0.6^2)
    for (let i = 0; i < SAMPLE_SIZE; i++) {
      const x = item(rng.normal([], 0, 1))
      const eps = item(rng.normal([], 0, 0.6))
      const y = 0.75 * x + eps
      xs.push(x)
      ys.push(y)
    }

    // Determine missingness indicator for Y
    // R = 1 means observed, R = 0 means missing
    const isObserved: boolean[] = []

    if (values.mechanism === 'mcar') {
      for (let i = 0; i < SAMPLE_SIZE; i++) {
        isObserved.push(item(rng.uniform([])) >= values.missingRate)
      }
    } else if (values.mechanism === 'mar') {
      // Missingness in Y depends on X: sort or score by X
      // Sigmoid probability of missingness: P(missing) = sigmoid(k * (X - c))
      // Adjust shift so expected missing rate aligns with target
      // Missingness in Y depends on X: sort or score by X
      // Sigmoid probability of missingness: P(missing) = sigmoid(k * (X - c))
      // Adjust shift so expected missing rate aligns with target
      const scores = xs.map((x) => x)
      const sorted = [...scores].sort((a, b) => a - b)
      const cutIdx = Math.floor((1 - values.missingRate) * SAMPLE_SIZE)
      const cutoff = sorted[Math.min(SAMPLE_SIZE - 1, Math.max(0, cutIdx))]
      for (let i = 0; i < SAMPLE_SIZE; i++) {
        // Points with X > cutoff have higher probability of being missing
        // Points with X > cutoff have higher probability of being missing
        const probMis =
          xs[i] > cutoff ? Math.min(0.95, values.missingRate * 1.8) : Math.max(0.05, values.missingRate * 0.2)
        isObserved.push(item(rng.uniform([])) >= probMis)
      }
    } else {
      // MNAR: Missingness in Y depends on Y itself!
      // Points with high Y are hidden (e.g. high earners omitting salary)
      // MNAR: Missingness in Y depends on Y itself!
      // Points with high Y are hidden (e.g. high earners omitting salary)
      const sorted = [...ys].sort((a, b) => a - b)
      const cutIdx = Math.floor((1 - values.missingRate) * SAMPLE_SIZE)
      const cutoff = sorted[Math.min(SAMPLE_SIZE - 1, Math.max(0, cutIdx))]
      for (let i = 0; i < SAMPLE_SIZE; i++) {
        const probMis =
          ys[i] > cutoff ? Math.min(0.95, values.missingRate * 1.8) : Math.max(0.05, values.missingRate * 0.2)
        isObserved.push(item(rng.uniform([])) >= probMis)
      }
    }

    const obsX: number[] = []
    const obsY: number[] = []
    const misX: number[] = []
    const misY: number[] = []

    for (let i = 0; i < SAMPLE_SIZE; i++) {
      if (isObserved[i]) {
        obsX.push(xs[i])
        obsY.push(ys[i])
      } else {
        misX.push(xs[i])
        misY.push(ys[i])
      }
    }

    // Population true stats
    const trueMeanY = mean(ys)

    // Observed sample stats (complete case analysis)
    const nObs = obsY.length
    const obsMeanY = nObs > 0 ? mean(obsY) : 0
    const obsMeanX = nObs > 0 ? mean(obsX) : 0

    // OLS fit on the observed cases
    const ols = nObs >= 2 ? linearModel({ alpha: 0 }).fit({ x: obsX.map((x) => [x]), y: obsY }).params : undefined
    const obsSlope = ols?.coef[0] ?? 0.75
    const obsIntercept = ols?.intercept ?? obsMeanY - obsSlope * obsMeanX

    // Regression curves from -3 to 3
    const curveX = [-3, -2, -1, 0, 1, 2, 3]
    const trueLineY = curveX.map((x) => 0.75 * x)
    const obsLineY = curveX.map((x) => obsIntercept + obsSlope * x)

    return {
      obsX,
      obsY,
      misX,
      misY,
      trueMeanY,
      obsMeanY,
      obsSlope,
      trueSlope: 0.75,
      actualMisRate: SAMPLE_SIZE > 0 ? misX.length / SAMPLE_SIZE : 0,
      curveX,
      trueLineY,
      obsLineY,
    }
  }, [values.mechanism, values.missingRate, values.seed])

  const meanBias = Math.abs(data.obsMeanY - data.trueMeanY)
  const slopeBias = Math.abs(data.obsSlope - data.trueSlope)

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'observed points (complete cases)', x: data.obsX, y: data.obsY, colour: t.tab0, size: 5 },
            { name: 'missing values in $Y$ (unobserved)', x: data.misX, y: data.misY, colour: t.tab1, size: 5 },
          ]),
          lines([
            {
              name: 'true population line ($\\beta_1 = 0.75$)',
              x: data.curveX,
              y: data.trueLineY,
              colour: t.tab2,
              dash: 'dashed',
              width: 2,
            },
            { name: 'complete-case OLS fit', x: data.curveX, y: data.obsLineY, colour: t.tab0, width: 2.5 },
          ]),
        ],
        {
          figure: fig,
          title: 'Observed vs unobserved observations',
          x: { label: 'feature $X$ (fully observed)', limits: [-3, 3] },
          y: { label: 'target $Y$ (subject to missingness)', limits: [-3, 3] },
        },
      ),
    [data, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Rubin missingness mechanisms and estimation bias"
      caption="160 draws of $Y = 0.75 X + \varepsilon$, with $X$ standard normal and noise $\varepsilon$ of standard deviation 0.6, with the chosen fraction of the $Y$ values removed. Observed points are blue and removed ones orange; the complete-case regression line (blue) is drawn with the true line of slope 0.75 (green, dashed). Under MCAR each value is removed by an independent coin flip, and the observed rows are a random sample. Under MAR values are removed mostly where $X$ is large: the mean of the observed $Y$ is shifted, but the regression slope $\beta_1$ stays unbiased. Under MNAR values are removed mostly where $Y$ itself is large: the observed mean falls and the slope flattens."
      controls={
        <>
          <Select
            label="mechanism"
            value={values.mechanism}
            options={MECHANISM_OPTIONS}
            onChange={(v) => set({ mechanism: v })}
          />
          <NumberField
            label="missingness fraction"
            value={values.missingRate}
            onChange={(v) => set({ missingRate: v })}
            min={0.1}
            max={0.7}
            step={0.05}
          />
          <NumberField
            label="sample seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            integer
          />
        </>
      }
      readouts={[
        { label: 'missing fraction', value: `${(data.actualMisRate * 100).toFixed(0)}%` },
        {
          label: 'marginal mean $Y$ (obs vs true)',
          value: `${data.obsMeanY.toFixed(2)} vs ${data.trueMeanY.toFixed(2)}`,
        },
        { label: 'mean bias $|\\Delta\\mu|$', value: meanBias.toFixed(2) },
        { label: 'OLS slope $\\beta_1$ (obs vs true)', value: `${data.obsSlope.toFixed(2)} vs 0.75` },
        { label: 'slope bias $|\\Delta\\beta|$', value: slopeBias.toFixed(2) },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}

import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { breuschPagan, heteroscedasticRegressor } from 'omai-engine/linear'
import { funnel, lineAt, lineFit, residualsOf } from '../_shared/robust'

/** The 5% to 95% multiplier of a Gaussian: Phi^-1(0.95). */
const Z90 = 1.6448536269514722
const BASE_SD = 0.15
const GRID = Array.from({ length: 51 }, (_, i) => i / 50)

/** Constant-variance and log-linear-variance fits to funnel data, with their 90% bands and their coverage on new data. */
export function VarianceBands() {
  const t = useTokens()
  const { values, set } = useParams({ growth: 1.5, n: 150, seed: 2 })
  const { growth, n, seed } = values
  const sd = useCallback((v: number) => BASE_SD * Math.exp(growth * v), [growth])

  const result = useMemo(() => {
    const train = funnel(seed, 10, { n, intercept: 1, slope: 2, sd })
    const test = funnel(seed, 11, { n: 4000, intercept: 1, slope: 2, sd })
    const ols = lineFit(train.x, train.y)
    const rss = residualsOf(ols, train.x, train.y).reduce((s, r) => s + r * r, 0)
    const s = Math.sqrt(rss / (n - 2))
    const fit = heteroscedasticRegressor({ method: 'ml' }).fit({ x: train.x.map((v) => [v]), y: train.y })
    const mean = { intercept: fit.params.intercept, slope: fit.params.coef[0] ?? 0 }
    const [gx = 0, g0 = 0] = fit.params.gamma
    const sigma = (v: number) => Math.exp((g0 + gx * v) / 2)
    const pValue = breuschPagan({ x: train.x.map((v) => [v]), y: train.y }).pValue
    // Coverage of each 90% band on new points, for x below and above 0.5.
    const cover = (inside: (v: number, y: number) => boolean, low: boolean) => {
      const idx = test.x.map((v, i) => (v < 0.5 === low ? i : -1)).filter((i) => i >= 0)
      return idx.filter((i) => inside(test.x[i] ?? 0, test.y[i] ?? 0)).length / Math.max(1, idx.length)
    }
    const inConstant = (v: number, y: number) => Math.abs(y - lineAt(ols, v)) <= Z90 * s
    const inModelled = (v: number, y: number) => Math.abs(y - lineAt(mean, v)) <= Z90 * sigma(v)
    return {
      train,
      ols,
      s,
      mean,
      gamma: [g0, gx],
      sigma,
      pValue,
      constant: [cover(inConstant, true), cover(inConstant, false)],
      modelled: [cover(inModelled, true), cover(inModelled, false)],
    }
  }, [seed, n, sd])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 'constant variance, 90%',
              x: GRID,
              lower: GRID.map((v) => lineAt(result.ols, v) - Z90 * result.s),
              upper: GRID.map((v) => lineAt(result.ols, v) + Z90 * result.s),
              colour: t.tab1,
              opacity: 0.15,
            },
            {
              name: 'log-linear variance, 90%',
              x: GRID,
              lower: GRID.map((v) => lineAt(result.mean, v) - Z90 * result.sigma(v)),
              upper: GRID.map((v) => lineAt(result.mean, v) + Z90 * result.sigma(v)),
              colour: t.tab2,
              opacity: 0.3,
            },
          ]),
          lines([
            {
              name: 'true 5% and 95%',
              x: GRID,
              y: GRID.map((v) => 1 + 2 * v - Z90 * sd(v)),
              colour: t.fg,
              dash: 'dashed',
              width: 1,
            },
            { x: GRID, y: GRID.map((v) => 1 + 2 * v + Z90 * sd(v)), colour: t.fg, dash: 'dashed', width: 1 },
          ]),
          points([{ name: 'data', x: result.train.x, y: result.train.y, colour: t.tab0, size: 4, opacity: 0.7 }]),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$y$' } },
      ),
    [result, sd, t],
  )

  const pct = (v: number) => `${formatNumber(100 * v)}%`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Modelling the variance as well as the mean"
      caption={`${n} points (blue) with mean $1 + 2x$ and Gaussian noise of standard deviation $0.15\\exp(${formatNumber(growth)}x)$, so the log-variance is linear in $x$. Orange: least squares with one residual variance, giving a band of constant width. Green: the mean and the log-variance fitted jointly by maximum likelihood (omai's heteroscedasticRegressor), giving a band that widens with $x$. The dashed ink lines are the true 5% and 95% quantiles. Coverage is measured on 4000 new points, separately for $x$ below and above 0.5: the constant band is too wide on the left and too narrow on the right, though it covers about 90% overall. The modelled band's own coverage moves by a few points from seed to seed, because ${n} points estimate the variance less precisely than the mean.`}
      controls={
        <>
          <NumberField
            label="noise growth"
            value={growth}
            onChange={(v) => set({ growth: v })}
            min={0}
            max={2.5}
            step={0.1}
            ladder={[0, 0.5, 1.5, 2.5]}
          />
          <NumberField
            label="points"
            value={n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={1000}
            integer
            ladder={[30, 150, 500]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        {
          label: 'constant band coverage, x < 0.5 / x ≥ 0.5',
          value: `${pct(result.constant[0] ?? 0)} / ${pct(result.constant[1] ?? 0)}`,
        },
        {
          label: 'modelled band coverage, x < 0.5 / x ≥ 0.5',
          value: `${pct(result.modelled[0] ?? 0)} / ${pct(result.modelled[1] ?? 0)}`,
        },
        {
          label: 'log-variance slope: fitted / true',
          value: `${formatNumber(result.gamma[1] ?? 0)} / ${formatNumber(2 * growth)}`,
        },
        { label: 'Breusch–Pagan p-value', value: formatNumber(result.pValue) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

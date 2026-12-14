import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normal } from 'omai-engine/dists'
import { linearModel } from 'omai-engine/linear'
import { trapezoid } from 'omai-engine/numerics/quadrature'
import { Generator } from 'omai-engine/random'
import { importanceEss } from 'omai-engine/sampling'
import { item, linspace, toFlat } from 'omai-engine/tensor'

// Shimodaira's (2000) example: y = −x + x³ + noise, training inputs from N(0.5, 0.5²), a linear model.
const N = 100
const SRC_MEAN = 0.5
const SRC_SD = 0.5
const TGT_SD = 0.3
const NOISE_SD = 0.3
const Y_FLOOR = -1.5
const truth = (x: number) => -x + x ** 3
const GRID = toFlat(linspace(-1.5, 2, 141))

const DATA = (() => {
  const r = new Generator(5)
  const x = Array.from({ length: N }, () => SRC_MEAN + SRC_SD * item(r.normal([])))
  return { x, y: x.map((v) => truth(v) + NOISE_SD * item(r.normal([]))) }
})()
const SOURCE_DENSITY = toFlat(normal(SRC_MEAN, SRC_SD).prob(DATA.x))

type Line = { a: number; b: number }

/** Weighted least squares for y ≈ a + b x. */
function wls(w: number[]): Line {
  const fit = linearModel({ family: 'gaussian', alpha: 0 }).fit({ x: DATA.x.map((v) => [v]), y: DATA.y, weights: w })
  return { a: fit.params.intercept, b: fit.params.coef[0] }
}

/** Expected squared error of a line under the target input distribution, including the noise. */
function targetMse(fit: Line, mean: number) {
  const xs = toFlat(linspace(mean - 5 * TGT_SD, mean + 5 * TGT_SD, 400))
  const p = toFlat(normal(mean, TGT_SD).prob(xs))
  const integrand = xs.map((x, i) => (truth(x) - fit.a - fit.b * x) ** 2 * p[i])
  return item(trapezoid(integrand, { dx: xs[1] - xs[0] })) + NOISE_SD ** 2
}

export function CovariateShift() {
  const t = useTokens()
  const { values, set } = useParams({ mean: 0, lambda: 1 })
  const { mean, lambda } = values

  const result = useMemo(() => {
    // Importance weights p_t(x)/p_s(x), flattened by the exponent λ (λ = 0: ordinary least squares).
    const target = toFlat(normal(mean, TGT_SD).prob(DATA.x))
    const w = target.map((p, i) => (p / SOURCE_DENSITY[i]) ** lambda)
    const plain = wls(new Array(N).fill(1))
    const weighted = wls(w)
    const ess = importanceEss(w.map((v) => Math.log(v)))
    const density = toFlat(normal(mean, TGT_SD).prob(GRID)).map((p) => Y_FLOOR + p * 0.8)
    return {
      plain,
      weighted,
      density,
      plainMse: targetMse(plain, mean),
      weightedMse: targetMse(weighted, mean),
      ess,
    }
  }, [mean, lambda])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 'target input density (scaled)',
              x: GRID,
              lower: GRID.map(() => Y_FLOOR),
              upper: result.density,
              colour: t.tab2,
              opacity: 0.25,
            },
          ]),
          points([{ name: 'training data (source)', x: DATA.x, y: DATA.y, colour: t.muted, opacity: 0.7 }]),
          lines([
            { x: GRID, y: result.density, colour: t.tab2, width: 1 },
            { name: 'true function', x: GRID, y: GRID.map(truth), colour: t.fg, width: 2 },
            {
              name: 'least squares',
              x: GRID,
              y: GRID.map((x) => result.plain.a + result.plain.b * x),
              colour: t.tab0,
              width: 2,
            },
            {
              name: 'importance-weighted',
              x: GRID,
              y: GRID.map((x) => result.weighted.a + result.weighted.b * x),
              colour: t.tab1,
              width: 2,
            },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [-1.5, 2] }, y: { label: '$y$', limits: [Y_FLOOR, 4] } },
      ),
    [result, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A linear model under covariate shift"
      purpose="Move the target input distribution and change the weight exponent to compare ordinary and importance-weighted least squares."
      caption="The true function is cubic and the model is a line, so the best line depends on where the inputs fall. Ordinary least squares (blue) fits the training inputs (grey); weighting each training point by $p_t(x)/p_s(x)$ (orange) fits the target inputs, shown as the shaded green density. The true function is ink. The exponent $\lambda$ trades the two: $\lambda = 1$ removes the bias but leaves few effective samples when the distributions differ a lot."
      controls={
        <>
          <NumberField
            label="target input mean"
            value={mean}
            onChange={(v) => set({ mean: v })}
            min={-0.5}
            max={1}
            step={0.05}
          />
          <NumberField
            label="weight exponent $\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0}
            max={1}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'target MSE, least squares', value: formatNumber(result.plainMse) },
        { label: 'target MSE, weighted', value: formatNumber(result.weightedMse) },
        { label: 'effective sample size', value: `${formatNumber(result.ess)} of ${N}` },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

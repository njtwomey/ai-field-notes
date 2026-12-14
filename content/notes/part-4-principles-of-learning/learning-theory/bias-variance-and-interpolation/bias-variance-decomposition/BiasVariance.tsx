import { useCallback, useMemo } from 'react'
import { cholesky, choSolve } from 'omai-engine/numerics/linalg'
import { orthovander } from 'omai-engine/numerics/polynomial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, matmul, toArray, toFlat, transpose } from 'omai-engine/tensor'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const MAX_DEGREE = 14
const MAX_N = 60
const MAX_FITS = 50
const GRID = toFlat(linspace(-1, 1, 161))
const truth = (x: number) => Math.exp(-x) * Math.sin(5 * x)

const dot = (a: readonly number[], b: readonly number[]) => a.reduce((s, ai, i) => s + ai * b[i], 0)

/**
 * Least-squares polynomial fits on a fixed design of n equally spaced inputs, in the Legendre basis (well conditioned
 * on [−1, 1]). For each degree the bias² and variance are exact: the fit at x is φ(x)ᵀG⁻¹Xᵀy with G = XᵀX, so its mean
 * is φ(x)ᵀG⁻¹Xᵀf and its variance σ²·φ(x)ᵀG⁻¹φ(x). `fitOf` applies the hat matrix Φ_grid G⁻¹Xᵀ to a training target.
 */
function analyse(n: number) {
  const xs = toFlat(linspace(-1, 1, n))
  const f = xs.map(truth)
  return Array.from({ length: MAX_DEGREE + 1 }, (_, d) => {
    const train = orthovander('legendre', xs, d)
    const grid = orthovander('legendre', GRID, d)
    const xt = transpose(train)
    const l = cholesky(matmul(xt, train))
    const hat = toArray(matmul(grid, choSolve(l, xt))) as number[][]
    const gridRows = toArray(grid) as number[][]
    const inner = toArray(transpose(choSolve(l, transpose(grid)))) as number[][]
    const fitOf = (y: readonly number[]) => hat.map((h) => dot(h, y))
    const meanFit = fitOf(f)
    const bias2 = meanFit.reduce((s, m, g) => s + (m - truth(GRID[g])) ** 2, 0) / GRID.length
    const spread = gridRows.reduce((s, q, g) => s + dot(q, inner[g]), 0) / GRID.length
    return { d, fitOf, meanFit, bias2, spread }
  })
}

/** Polynomial fits of increasing degree to many resampled datasets, with the exact bias², variance and their sum. */
export function BiasVariance() {
  const t = useTokens()
  const { values, set } = useParams({ degree: 3, n: 25, sigma: 0.4, count: 20 })

  // One fixed table of standard normals, so moving σ rescales the same noise rather than drawing new noise. Each
  // training set has its own stream, so raising the count adds fits without changing the earlier ones.
  const noise = useMemo(
    () =>
      Array.from({ length: MAX_FITS }, (_, k) => {
        const g = new Generator(keyFromPath(0, 11 * 1000 + k))
        return Array.from({ length: MAX_N }, () => item(g.normal([])))
      }),
    [],
  )
  const fits = useMemo(() => analyse(values.n), [values.n])
  const s2 = values.sigma ** 2
  const curves = useMemo((): Curve[] => {
    const ds = fits.map((r) => r.d)
    return [
      { name: 'bias$^2$', x: ds, y: fits.map((r) => Math.max(r.bias2, 1e-5)), colour: t.tab0, width: 2 },
      { name: 'variance', x: ds, y: fits.map((r) => s2 * r.spread), colour: t.tab1, width: 2 },
      {
        name: 'bias$^2$ + variance',
        x: ds,
        y: fits.map((r) => Math.max(r.bias2, 1e-5) + s2 * r.spread),
        colour: t.tab2,
        width: 2,
      },
    ]
  }, [fits, s2, t])

  const chosen = fits[values.degree]
  const panel = useMemo((): Curve[] => {
    const xs = toFlat(linspace(-1, 1, values.n))
    const fx: number[] = []
    const fy: number[] = []
    // All fits go in one series, separated by gaps, so the legend has one entry and the chart one line series.
    for (let r = 0; r < values.count; r++) {
      const fit = chosen.fitOf(xs.map((x, i) => truth(x) + values.sigma * noise[r][i]))
      GRID.forEach((x, g) => {
        fx.push(x)
        fy.push(fit[g])
      })
      fx.push(NaN)
      fy.push(NaN)
    }
    const thin = values.count > 1
    return [
      {
        name: thin ? `${values.count} fits to resampled data` : 'one fit to resampled data',
        x: fx,
        y: fy,
        colour: t.tab1,
        width: thin ? 1 : 2,
        opacity: thin ? 0.45 : 1,
      },
      { name: 'average fit', x: GRID, y: chosen.meanFit, colour: t.tab0, width: 2 },
      { name: 'true function', x: GRID, y: GRID.map(truth), colour: t.fg, width: 2, dash: 'dashed' },
    ]
  }, [chosen, values.n, values.sigma, noise, values.count, t])

  const bias2 = chosen.bias2
  const variance = s2 * chosen.spread

  const buildFits = useCallback(
    (fig: Figure) =>
      cartesian([lines(panel)], {
        figure: fig,
        x: { label: '$x$', limits: [-1, 1] },
        y: { label: '$y$', limits: [-3, 3] },
      }),
    [panel],
  )
  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'polynomial degree', limits: [0, MAX_DEGREE] },
        y: { label: 'error', limits: [1e-3, 3], scale: 'log' },
      }),
    [curves],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bias and variance of polynomial fits"
      caption="The true function is $e^{-x} \sin 5x$ on $n$ equally spaced inputs, with Gaussian noise of standard deviation $\sigma$. Left: least-squares fits of the chosen degree to independent noisy datasets (light lines; the training sets slider sets how many), the exact average fit over all datasets (solid) and the truth (dashed). Right: bias$^2$ and variance averaged over $x$, computed exactly, against degree (log scale). Low degrees miss the shape in the same way every time; high degrees follow the noise and differ from dataset to dataset. Drag the degree line on the right or use the slider."
      controls={
        <>
          <NumberField
            label="polynomial degree"
            value={values.degree}
            onChange={(v) => set({ degree: v })}
            min={0}
            max={MAX_DEGREE}
            step={1}
            integer
          />
          <NumberField
            label="training points $n$"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={16}
            max={MAX_N}
            step={1}
            integer
          />
          <NumberField
            label="noise $\sigma$"
            value={values.sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="training sets"
            value={values.count}
            onChange={(v) => set({ count: v })}
            min={1}
            max={MAX_FITS}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'bias$^2$', value: formatNumber(bias2) },
        { label: 'variance', value: formatNumber(variance) },
        { label: 'expected test error ($+\\sigma^2$)', value: formatNumber(bias2 + variance + s2) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 320} narrowAspect={350 / 320} build={buildFits} />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 320}
          narrowAspect={350 / 320}
          build={buildErrors}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={values.degree}
              onChange={(v) => set({ degree: v })}
              min={0}
              max={MAX_DEGREE}
              step={1}
              label="degree"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

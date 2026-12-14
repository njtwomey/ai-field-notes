import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { Button } from '@/components/ui/button'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { addDiagonal, cholesky, gram, logMarginal, makeKernel, posterior, gridMaximum } from '../_shared/gp'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const N = 20
const TRUE_ELL = 1
const TRUE_NOISE = 0.25
const ELL_RANGE: [number, number] = [-1, 1.3]
const NOISE_RANGE: [number, number] = [-2, 0.2]
const LOG_ELL = toFlat(linspace(ELL_RANGE[0], ELL_RANGE[1], 40))
const LOG_NOISE = toFlat(linspace(NOISE_RANGE[0], NOISE_RANGE[1], 40))
const GRID = toFlat(linspace(-5, 5, 121))
const X_RANGE: [number, number] = [-5, 5]
const Y_RANGE: [number, number] = [-3, 3]
/** Colour only the top 30 nats, so the ridge and its maxima stand out from the steep walls. */
const DEPTH = 30

/** Rounds a log₁₀ value to the slider step of 0.01 and keeps it in its range. */
const snap = (v: number, [lo, hi]: [number, number]) => Math.min(hi, Math.max(lo, Math.round(v * 100) / 100))

/** A draw from a GP with squared exponential covariance, σ_f = 1 and ℓ = 1, observed with noise sd 0.25. */
function makeData(seed: number) {
  const g = new Generator(keyFromPath(0, seed))
  const x = Array.from({ length: N }, () => -4.5 + 9 * item(g.uniform([]))).sort((a, b) => a - b)
  const k = makeKernel('se', { ell: TRUE_ELL, sf: 1 })
  const L = cholesky(addDiagonal(gram(k, x, x), 1e-8))
  const z = x.map(() => item(g.normal([])))
  const y = x.map((_, i) => L[i].reduce((s, v, j) => s + v * z[j], 0) + TRUE_NOISE * item(g.normal([])))
  return { x, y }
}

/** The log marginal likelihood over length-scale and noise level, with the fit at the chosen point. */
export function MarginalLikelihood() {
  const t = useTokens()
  const fmtPow = (v: number) => formatNumber(10 ** v)
  const { values: state, set } = useParams({ logEll: -0.6, logNoise: -1.5, seed: 4 })
  const data = useMemo(() => makeData(state.seed), [state.seed])

  const surface = useMemo(() => {
    const z = LOG_NOISE.map((ln) =>
      LOG_ELL.map(
        (le) => logMarginal(makeKernel('se', { ell: 10 ** le, sf: 1 }), data.x, data.y, 10 ** (2 * ln)).value,
      ),
    )
    const best = gridMaximum(z)
    const range: [number, number] = [best.value - DEPTH, best.value]
    return { z: z.map((row) => row.map((v) => Math.max(v, range[0]))), best, range }
  }, [data])

  const fit = useMemo(() => {
    const k = makeKernel('se', { ell: 10 ** state.logEll, sf: 1 })
    const noiseVar = 10 ** (2 * state.logNoise)
    const post = posterior(k, data.x, data.y, noiseVar, GRID)
    return { post, lml: logMarginal(k, data.x, data.y, noiseVar) }
  }, [data, state.logEll, state.logNoise])

  const toBest = () => set({ logEll: LOG_ELL[surface.best.j], logNoise: LOG_NOISE[surface.best.i] })

  const raster = useMemo(
    () =>
      heatmap(surface.z, {
        x: LOG_ELL,
        y: LOG_NOISE,
        ramp: palette.sequential,
        range: surface.range,
        label: '$\\ln p(y \\mid \\theta)$',
      }),
    [surface],
  )
  const buildSurface = useCallback(
    (fig: Figure) =>
      cartesian([raster], {
        figure: fig,
        x: { label: '$\\log_{10} \\ell$', limits: ELL_RANGE },
        y: { label: '$\\log_{10} \\sigma_n$', limits: NOISE_RANGE },
      }),
    [raster],
  )

  const buildFit = useCallback(
    (fig: Figure) => {
      const sd = fit.post.variance.map(Math.sqrt)
      return cartesian(
        [
          lines([
            {
              name: 'mean + 2 sd',
              x: GRID,
              y: fit.post.mean.map((m, i) => m + 2 * sd[i]),
              colour: t.tab0,
              dash: 'dashed',
            },
            {
              name: 'mean − 2 sd',
              x: GRID,
              y: fit.post.mean.map((m, i) => m - 2 * sd[i]),
              colour: t.tab0,
              dash: 'dashed',
            },
            { name: 'posterior mean', x: GRID, y: fit.post.mean, colour: t.tab0 },
          ]),
          points([{ name: 'data', x: data.x, y: data.y, colour: t.tab1 }]),
        ],
        { figure: fig, x: { label: '$x$', limits: X_RANGE }, y: { label: '$y$', limits: Y_RANGE } },
      )
    },
    [fit, data, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The marginal likelihood as a function of length-scale and noise"
      caption="Left: $\ln p(y \mid \ell, \sigma_n)$ for 20 points drawn from a GP with $\ell = 1$ and noise sd 0.25, over $\log_{10} \ell$ (horizontal) and $\log_{10} \sigma_n$ (vertical), with $\sigma_f = 1$. Drag the point to choose the hyperparameters; the right panel shows the resulting posterior. The bottom left explains the data as a rapidly varying function with no noise; the right side explains it as a flat function with large noise. The marginal likelihood prefers the setting in between, where the data-fit and complexity terms balance. Some seeds give two local maxima, one for each explanation."
      controls={
        <>
          <NumberField
            label="length-scale $\ell$"
            value={10 ** state.logEll}
            onChange={(v) => set({ logEll: snap(Math.log10(v), ELL_RANGE) })}
            min={10 ** ELL_RANGE[0]}
            max={10 ** ELL_RANGE[1]}
            log
          />
          <NumberField
            label="noise sd $\sigma_n$"
            value={10 ** state.logNoise}
            onChange={(v) => set({ logNoise: snap(Math.log10(v), NOISE_RANGE) })}
            min={10 ** NOISE_RANGE[0]}
            max={10 ** NOISE_RANGE[1]}
            log
          />
          <NumberField
            label="data seed"
            value={state.seed}
            onChange={(seed) => set({ seed })}
            min={1}
            max={20}
            step={1}
            integer
          />
          <Button variant="outline" size="sm" onClick={toBest}>
            Go to the maximum
          </Button>
        </>
      }
      readouts={[
        { label: '$\\ln p(y \\mid \\theta)$', value: formatNumber(fit.lml.value) },
        { label: 'data fit $-\\frac{1}{2} y^\\top K^{-1} y$', value: formatNumber(fit.lml.dataFit) },
        { label: 'complexity $-\\frac{1}{2} \\ln |K|$', value: formatNumber(fit.lml.complexity) },
        {
          label: 'grid maximum at $\\ell, \\sigma_n$',
          value: `${fmtPow(LOG_ELL[surface.best.j])}, ${fmtPow(LOG_NOISE[surface.best.i])}`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.05}
          build={buildSurface}
          overlay={
            <DraggablePoints
              points={[[state.logEll, state.logNoise]]}
              constrain={inBox(ELL_RANGE, NOISE_RANGE)}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ logEll: snap(p[0], ELL_RANGE), logNoise: snap(p[1], NOISE_RANGE) })
              }}
              colour={t.tab2}
              labels={['(ℓ, σ_n)']}
            />
          }
        />
        <ResponsiveChart aspect={1.05} build={buildFit} />
      </div>
    </FigureFrame>
  )
}

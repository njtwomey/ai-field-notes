import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { logDet } from '../../regression/nonlinear-regression/_shared/splines'
import {
  cholesky,
  crossProduct,
  derivativePenalty,
  designMatrix,
  penalisedFit,
  times,
  uniformKnots,
} from '../_shared/core-smoothing'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const N = 100
const K = 17
const MAX_DRAWS = 50
const GRID = toFlat(linspace(0, 1, 121))
const LOG_LAMBDAS = toFlat(linspace(-9, 1, 51))
const truth = (x: number) => Math.sin(2 * Math.PI * x) * Math.exp(-x) + 0.5 * x

/** Several curves on one x grid as one curve, broken by NaN between them (one legend entry). */
const joined = (ys: number[][]) => ({
  x: ys.flatMap((_, i) => (i === 0 ? GRID : [NaN, ...GRID])),
  y: ys.flatMap((y, i) => (i === 0 ? y : [NaN, ...y])),
})

export function PosteriorBands() {
  const { values, set } = useParams({ logLambda: -5, noise: 0.3, showDraws: true as boolean, count: 20, seed: 1 })
  const tk = useTokens()

  const data = useMemo(() => {
    const r = new Generator(keyFromPath(0, values.seed))
    const x = Array.from({ length: N }, () => item(r.uniform([])))
    const eps = Array.from({ length: N }, () => item(r.normal([])))
    return { x, y: x.map((xi, i) => truth(xi) + values.noise * eps[i]) }
  }, [values.seed, values.noise])
  const t = useMemo(() => uniformKnots(K, 0, 1), [])
  const S = useMemo(() => derivativePenalty(t, 3, 2, 0, 1), [t])
  const B = useMemo(() => designMatrix(data.x, t), [data, t])
  const BtB = useMemo(() => crossProduct(B), [B])
  const gridB = useMemo(() => designMatrix(GRID, t), [t])
  const p = BtB.length

  // REML over a grid of λ, with σ² profiled out; the penalty's null space (straight lines) has dimension 2.
  const remlBest = useMemo(() => {
    let best = { score: Infinity, logLambda: 0 }
    for (const lg of LOG_LAMBDAS) {
      const lambda = 10 ** lg
      const f = penalisedFit(B, BtB, data.y, S, lambda)
      const A = BtB.map((row, j) => row.map((v, k) => v + lambda * S[j][k]))
      const score = (N - 2) * Math.log(f.rss + lambda * f.penalty) + logDet(A) - (p - 2) * Math.log(lambda)
      if (score < best.score) best = { score, logLambda: lg }
    }
    return best.logLambda
  }, [B, BtB, S, data, p])

  const fit = useMemo(
    () => penalisedFit(B, BtB, data.y, S, 10 ** values.logLambda),
    [B, BtB, S, data, values.logLambda],
  )
  const sigma2 = fit.rss / (N - fit.edf)
  // Bayesian posterior covariance V_β = (BᵀB + λS)⁻¹ σ̂²; pointwise standard error of f̂(x) is √(b(x)ᵀ V_β b(x)).
  const curve = times(gridB, fit.coef)
  const se = gridB.map((b) => Math.sqrt(sigma2 * times(fit.inv, b).reduce((acc, v, j) => acc + v * b[j], 0)))
  const upper = curve.map((c, i) => c + 1.96 * se[i])
  const lower = curve.map((c, i) => c - 1.96 * se[i])
  const covered = GRID.filter((x, i) => Math.abs(truth(x) - curve[i]) <= 1.96 * se[i]).length / GRID.length

  const factor = useMemo(() => cholesky(fit.inv.map((row) => row.map((v) => v * sigma2))), [fit, sigma2])
  // Draw k uses its own stream, so raising the count adds curves without redrawing the earlier ones.
  const draws = useMemo(() => {
    const L = factor
    return Array.from({ length: values.count }, (_, k) => {
      const r = new Generator(keyFromPath(0, (1000 + values.seed) * 1000 + k))
      const z = Array.from({ length: p }, () => item(r.normal([])))
      const beta = fit.coef.map((c, i) => c + L[i].reduce((acc, v, j) => acc + v * z[j], 0))
      return times(gridB, beta)
    })
  }, [factor, fit, gridB, p, values.seed, values.count])

  const build = useCallback(
    (fig: Figure) => {
      const shown = values.showDraws ? draws : []
      return cartesian(
        [
          ...(shown.length
            ? [
                lines([
                  {
                    name: 'posterior draws',
                    ...joined(shown),
                    colour: tk.tab3,
                    ...(shown.length > 1 ? { width: 1, opacity: 0.45 } : {}),
                  },
                ]),
              ]
            : []),
          points([{ name: 'data', x: data.x, y: data.y, colour: tk.muted }]),
          lines([
            { name: 'true f', x: GRID, y: GRID.map(truth), colour: tk.tab2, dash: 'dashed' },
            { name: '95% band', ...joined([upper, lower]), colour: tk.tab1 },
            { name: 'posterior mean f̂', x: GRID, y: curve, colour: tk.tab0 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 1] }, y: { label: 'f(x)', limits: [-2, 2.5] } },
      )
    },
    [values.showDraws, draws, data, upper, lower, curve, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Posterior bands and draws for a penalised spline"
      caption="A cubic spline with 20 B-splines and the penalty $\lambda \int f''(x)^2 \, dx$, fitted to 100 points. The band is $\hat{f}(x) \pm 1.96$ standard errors from the posterior covariance $(\Bmat^\top \Bmat + \lambda \Smat)^{-1} \hat\sigma^2$, and the light curves are draws of $f$ from that posterior; the draws slider sets how many. At small $\lambda$ the band is wide and the draws wiggle; at large $\lambda$ the band narrows around a straight line and misses the truth. The readout reports the fraction of the $x$ grid where the band contains the true curve: its average over many data sets is close to 95% near the REML choice of $\lambda$."
      controls={
        <>
          <NumberField
            label="log₁₀ λ"
            value={values.logLambda}
            onChange={(v) => set({ logLambda: v })}
            min={-9}
            max={1}
            step={0.1}
            format={(v) => v.toFixed(1)}
          />
          <NumberField
            label="noise σ"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <Toggle label="posterior draws" value={values.showDraws} onChange={(v) => set({ showDraws: v })} />
          <NumberField
            label="draws"
            value={values.count}
            onChange={(v) => set({ count: v })}
            min={1}
            max={MAX_DRAWS}
            step={1}
            integer
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} integer />
          <Button variant="outline" size="sm" onClick={() => set({ logLambda: remlBest })}>
            Set λ by REML
          </Button>
        </>
      }
      readouts={[
        { label: 'edf', value: formatNumber(fit.edf) },
        { label: 'σ̂', value: formatNumber(Math.sqrt(sigma2)) },
        { label: 'REML log₁₀ λ', value: remlBest.toFixed(1) },
        { label: 'truth inside band', value: `${Math.round(100 * covered)}% of x` },
      ]}
    >
      <ResponsiveChart aspect={720 / 340} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

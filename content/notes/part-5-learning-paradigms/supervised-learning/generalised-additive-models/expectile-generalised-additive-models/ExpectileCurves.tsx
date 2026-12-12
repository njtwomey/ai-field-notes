import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  addScaled,
  cholesky,
  cholSolve,
  crossprod,
  crossprodY,
  diffMatrix,
  dot,
  gram,
  psplineRow,
  type Matrix,
} from '../_shared/terms-psplines'
import { Generator, keyFromPath } from 'omai-engine/random'
import { brentq } from 'omai-engine/numerics/roots'
import { ndtr, normalPdf } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const mean = (xs: readonly number[]) => xs.reduce((a, b) => a + b, 0) / xs.length

const N = 300
const K = 15
const GRID = toFlat(linspace(0, 1, 121))
const BACKGROUND = [0.05, 0.25, 0.5, 0.75, 0.95]
const S = gram(diffMatrix(K, 2))
const location = (x: number) => 1 + 0.8 * Math.sin(2 * Math.PI * x)
const scale = (x: number) => 0.15 + 0.6 * x

/** The τ-expectile of the standard normal: the root of E(m − Z)⁺ / E|Z − m| = τ. */
function normalExpectile(tau: number): number {
  const lower = (m: number) => m * item(ndtr(m)) + item(normalPdf(m))
  const upper = (m: number) => item(normalPdf(m)) - m * (1 - item(ndtr(m)))
  return brentq((m) => lower(m) / (lower(m) + upper(m)) - tau, -6, 6, { xtol: 1e-15 }).root
}

/**
 * Asymmetric least squares with a P-spline: weight τ above the curve and 1 − τ below it, refit, and repeat until no
 * point changes side.
 */
function laws(B: Matrix, y: number[], tau: number, lambda: number) {
  let w = y.map(() => 0.5)
  let beta: number[] = []
  let iterations = 0
  while (iterations < 50) {
    beta = cholSolve(cholesky(addScaled(crossprod(B, w), [lambda, S])), crossprodY(B, y, w))
    iterations++
    const next = B.map((row, i) => (y[i] > dot(row, beta) ? tau : 1 - tau))
    if (next.every((v, i) => v === w[i])) break
    w = next
  }
  return { beta, iterations }
}

export function ExpectileCurves() {
  const { values, set } = useParams({ tau: 0.9, logLambda: 0, seed: 11 })
  const tk = useTokens()

  const data = useMemo(() => {
    const r = new Generator(keyFromPath(0, values.seed))
    const x = Array.from({ length: N }, () => item(r.uniform([])))
    const y = x.map((xi) => location(xi) + scale(xi) * item(r.normal([])))
    return { x, y, B: x.map((xi) => psplineRow(xi, 0, 1, K)) }
  }, [values.seed])
  const Bgrid = useMemo(() => GRID.map((g) => psplineRow(g, 0, 1, K)), [])

  const lambda = 10 ** values.logLambda
  const background = useMemo(() => BACKGROUND.map((t) => laws(data.B, data.y, t, lambda).beta), [data, lambda])
  const chosen = useMemo(() => laws(data.B, data.y, values.tau, lambda), [data, values.tau, lambda])
  const e = normalExpectile(values.tau)
  const below = mean(data.B.map((row, i) => (data.y[i] < dot(row, chosen.beta) ? 1 : 0)))

  const build = useCallback(
    (fig: Figure) => {
      const backgroundCurves = BACKGROUND.map((t, j) => ({
        name: `τ = ${t}`,
        x: GRID,
        y: Bgrid.map((row) => dot(row, background[j])),
        colour: tk.muted,
        width: 1,
        opacity: 0.7,
      }))
      return cartesian(
        [
          points([{ name: 'data', x: data.x, y: data.y, colour: tk.muted }]),
          lines([
            ...backgroundCurves,
            {
              name: 'true τ-expectile',
              x: GRID,
              y: GRID.map((g) => location(g) + scale(g) * e),
              colour: tk.tab2,
              dash: 'dashed',
            },
            { name: 'fitted τ-expectile', x: GRID, y: Bgrid.map((row) => dot(row, chosen.beta)), colour: tk.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 1] }, y: { label: 'y', limits: [-1.5, 3.5] } },
      )
    },
    [data, Bgrid, background, chosen, e, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Expectile curves by asymmetric least squares"
      caption={
        <>
          Three hundred points with a sinusoidal mean and a spread that grows from left to right. Grey curves are
          P-spline expectile fits at τ = 0.05, 0.25, 0.5, 0.75 and 0.95; the τ = 0.5 curve is the ordinary mean fit. The
          coloured curve is the fit at the chosen τ, and the dashed curve is the true τ-expectile of the Gaussian
          conditional distribution. The curves fan out where the noise is large. The readouts show the share of points
          below the fitted curve and the quantile level that the true τ-expectile corresponds to: for Gaussian noise the
          0.9-expectile is only about the 0.81-quantile.
        </>
      }
      controls={
        <>
          <NumberField
            label="τ"
            value={values.tau}
            onChange={(v) => set({ tau: v })}
            min={0.01}
            max={0.99}
            step={0.01}
          />
          <NumberField
            label="log₁₀ λ"
            value={values.logLambda}
            onChange={(v) => set({ logLambda: v })}
            min={-2}
            max={4}
            step={0.1}
            format={(v) => v.toFixed(1)}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} integer />
        </>
      }
      readouts={[
        { label: 'share of y below the fit', value: formatNumber(below) },
        { label: 'quantile level of the true τ-expectile', value: formatNumber(item(ndtr(e))) },
        { label: 'reweighting iterations', value: String(chosen.iterations) },
      ]}
    >
      <ResponsiveChart aspect={720 / 340} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

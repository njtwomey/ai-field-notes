import { useMemo } from 'react'
import { NumberField, useParams } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ConstrainedExplorer, type ConstrainedProblem } from './ConstrainedExplorer'

/**
 * Minimise the variance wᵀΣw of a two-asset portfolio subject to w₁ + w₂ = 1, with Σ built from the two volatilities
 * and their correlation. Short positions (negative weights) are allowed.
 */
function problem(s1: number, s2: number, rho: number): ConstrainedProblem {
  const c = rho * s1 * s2
  return {
    f: (w1, w2) => s1 * s1 * w1 * w1 + 2 * c * w1 * w2 + s2 * s2 * w2 * w2,
    gradF: (w1, w2) => [2 * (s1 * s1 * w1 + c * w2), 2 * (c * w1 + s2 * s2 * w2)],
    gradG: () => [1, 1],
    curve: (w1) => [w1, 1 - w1],
    tRange: [-0.5, 1.5],
    xRange: [-0.5, 1.5],
    yRange: [-0.5, 1.5],
    goal: 'min',
  }
}

/** The closed form w* = Σ⁻¹1 / 1ᵀΣ⁻¹1 and its variance 1 / 1ᵀΣ⁻¹1. */
function solution(s1: number, s2: number, rho: number) {
  const c = rho * s1 * s2
  const denom = s1 * s1 + s2 * s2 - 2 * c
  const w1 = (s2 * s2 - c) / denom
  const variance = (s1 * s1 * s2 * s2 - c * c) / denom
  return { w1, w2: 1 - w1, variance }
}

const VOLATILITY = { min: 0.05, max: 0.4, step: 0.01 }

export function MinimumVariancePortfolio() {
  const { values: state, set } = useParams({ t: 0.2, s1: 0.2, s2: 0.3, rho: 0.2 })
  const p = useMemo(() => problem(state.s1, state.s2, state.rho), [state.s1, state.s2, state.rho])
  const sol = solution(state.s1, state.s2, state.rho)
  return (
    <ConstrainedExplorer
      t={state.t}
      onT={(t) => set({ t })}
      tStep={0.005}
      controls={
        <>
          <NumberField label="volatility $\sigma_1$" value={state.s1} onChange={(s1) => set({ s1 })} {...VOLATILITY} />
          <NumberField label="volatility $\sigma_2$" value={state.s2} onChange={(s2) => set({ s2 })} {...VOLATILITY} />
          <NumberField
            label="correlation $\rho$"
            value={state.rho}
            onChange={(rho) => set({ rho })}
            min={-0.95}
            max={0.95}
            step={0.05}
          />
        </>
      }
      problem={p}
      title="The minimum-variance portfolio of two assets"
      caption="Left: contours of the portfolio variance $w^\top \Sigma w$ over the weights (grey), the budget line $w_1 + w_2 = 1$, and the arrow of $\nabla f = 2\Sigma w$ against the line's normal $(1, 1)$. Drag the point along the line; weights outside $[0, 1]$ are short positions. Set the two volatilities and their correlation with the sliders. Right: the variance along the line against $w_1$."
      xLabel="w₁"
      yLabel="w₂"
      tLabel="weight w₁ in asset 1"
      tSymbol="w₁"
      fLabel="variance"
      readout={({ value }) => [
        { label: 'portfolio volatility', value: formatNumber(Math.sqrt(value)) },
        {
          label: '$w^* = \\Sigma^{-1}\\mathbf{1} / \\mathbf{1}^\\top \\Sigma^{-1} \\mathbf{1}$',
          value: `(${formatNumber(sol.w1)}, ${formatNumber(sol.w2)})`,
        },
        {
          label: '$\\sigma^* = (\\mathbf{1}^\\top \\Sigma^{-1} \\mathbf{1})^{-1/2}$',
          value: formatNumber(Math.sqrt(sol.variance)),
        },
        { label: '$\\lambda^* = 2\\sigma^{*2}$', value: formatNumber(2 * sol.variance) },
      ]}
    />
  )
}

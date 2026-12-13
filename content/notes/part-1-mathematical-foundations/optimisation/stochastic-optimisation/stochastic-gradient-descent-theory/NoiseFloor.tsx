import { useCallback, useMemo, useState } from 'react'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

/** f(x) = ½(λ₁x₁² + λ₂x₂²) with gradient noise of standard deviation σ in each coordinate; x* = 0. */
const LAMBDA = [1, 0.2] as const
const MU = LAMBDA[1]
const START: [number, number] = [2, 2]
const RUNS = 20

type Curves = { constant: number[]; decaying: number[]; averaged: number[] }

/** Mean squared distance to x* over RUNS seeded runs, for a constant step, a decaying step and iterate averaging. */
function simulate(eta: number, sigma: number, steps: number, seed: number): Curves {
  const out: Curves = {
    constant: new Array(steps + 1).fill(0),
    decaying: new Array(steps + 1).fill(0),
    averaged: new Array(steps + 1).fill(0),
  }
  const sq = (v: number[]) => v[0] * v[0] + v[1] * v[1]
  for (let r = 0; r < RUNS; r++) {
    const g = new Generator(keyFromPath(0, seed * 1000 + r))
    const normal = () => item(g.normal([]))
    const a = [...START]
    const b = [...START]
    const avg = [...START]
    out.constant[0] += sq(a) / RUNS
    out.decaying[0] += sq(b) / RUNS
    out.averaged[0] += sq(avg) / RUNS
    for (let k = 0; k < steps; k++) {
      // Robbins–Monro schedule: starts at η and decays like 1/(μk).
      const etaK = eta / (1 + MU * eta * k)
      for (let i = 0; i < 2; i++) {
        const noise = sigma * normal()
        a[i] -= eta * (LAMBDA[i] * a[i] + noise)
        b[i] -= etaK * (LAMBDA[i] * b[i] + sigma * normal())
        // Polyak–Ruppert: running mean of the constant-step iterates x₁ … x_{k+1}.
        avg[i] = k === 0 ? a[i] : avg[i] + (a[i] - avg[i]) / (k + 1)
      }
      out.constant[k + 1] += sq(a) / RUNS
      out.decaying[k + 1] += sq(b) / RUNS
      out.averaged[k + 1] += sq(avg) / RUNS
    }
  }
  return out
}

/** A range that covers every range shown so far and never shrinks, so the axes hold still while the controls move. */
function useHeld(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** The whole decades around the positive values, for a log axis. */
function decades(values: readonly number[]): Range {
  const [lo, hi] = extentOf(values.filter((v) => v > 0)) ?? [0.1, 1]
  return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
}

export function NoiseFloor() {
  const tokens = useTokens()
  const { values: state, set } = useParams({ logEta: -1, sigma: 1, steps: 1000, seed: 1 })

  const eta = 10 ** state.logEta
  const curves = useMemo(
    () => simulate(eta, state.sigma, state.steps, state.seed),
    [eta, state.sigma, state.steps, state.seed],
  )
  // Stationary E‖x − x*‖² for constant steps: Σᵢ ησ² / (λᵢ(2 − ηλᵢ)).
  const floor = LAMBDA.reduce((s, l) => s + (eta * state.sigma * state.sigma) / (l * (2 - eta * l)), 0)

  const kRange = useHeld([0, state.steps])
  const yRange = useHeld(decades([...curves.constant, ...curves.decaying, ...curves.averaged, floor]))
  const build = useCallback(
    (fig: Figure) => {
      const ks = curves.constant.map((_, k) => k)
      return cartesian(
        [
          lines([
            { name: 'constant step $\\eta$', x: ks, y: curves.constant, colour: tokens.tab0 },
            { name: 'decaying step $\\eta/(1 + \\mu\\eta k)$', x: ks, y: curves.decaying, colour: tokens.tab1 },
            { name: 'average of constant-step iterates', x: ks, y: curves.averaged, colour: tokens.tab2 },
            {
              name: 'predicted noise floor',
              x: [0, state.steps],
              y: [floor, floor],
              colour: tokens.tab0,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'iteration $k$', limits: kRange },
          y: { label: 'mean $\\|x_k - x^*\\|^2$', scale: 'log', limits: yRange },
        },
      )
    },
    [curves, floor, state.steps, kRange, yRange, tokens],
  )

  const tail = curves.constant.slice(Math.floor(state.steps * 0.8))
  const measured = tail.reduce((s, v) => s + v, 0) / tail.length

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Constant steps stall at a noise floor"
      caption={`Mean squared distance to the minimiser over ${RUNS} runs of SGD on $f = \\frac{1}{2}(x_1^2 + 0.2 x_2^2)$, where each gradient carries Gaussian noise of standard deviation $\\sigma$ per coordinate. The constant step converges fast and then fluctuates around the dashed floor $\\eta\\sigma^2 \\sum_i 1/(\\lambda_i(2 - \\eta\\lambda_i))$. The decaying step and the running average both keep improving, roughly like $1/k$. Halve $\\eta$ and watch the floor halve.`}
      controls={
        <>
          <NumberField
            label="step size $\eta$"
            value={eta}
            onChange={(v) => set({ logEta: Math.round(Math.log10(v) * 20) / 20 })}
            min={10 ** -2.5}
            max={1}
            log
          />
          <NumberField
            label="noise $\sigma$"
            value={state.sigma}
            onChange={(sigma) => set({ sigma })}
            min={0.1}
            max={3}
            step={0.1}
          />
          <NumberField
            label="iterations"
            value={state.steps}
            onChange={(steps) => set({ steps })}
            min={100}
            max={3000}
            step={100}
            integer
          />
          <NumberField label="seed" value={state.seed} onChange={(seed) => set({ seed })} min={0} integer />
        </>
      }
      readouts={[
        { label: 'predicted floor', value: formatNumber(floor) },
        { label: 'measured (last 20%)', value: formatNumber(measured) },
        { label: 'decaying step, final', value: formatNumber(curves.decaying[state.steps]) },
        { label: 'average, final', value: formatNumber(curves.averaged[state.steps]) },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

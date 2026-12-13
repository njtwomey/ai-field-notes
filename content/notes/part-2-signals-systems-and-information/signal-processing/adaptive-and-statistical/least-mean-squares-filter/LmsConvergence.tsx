import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Controls, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { eigvalsh, toeplitz } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { adaptiveFilterAlgorithm } from 'omai-engine/signal'
import { item, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

const M = 8
const STEPS = 1500
const RUNS = 20
const NOISE = 0.01 // measurement-noise variance σ_v²
const UNKNOWN = [0.8, -0.5, 0.35, 0.2, -0.15, 0.1, 0.05, -0.02]
const T = Array.from({ length: STEPS }, (_, n) => n)
const clampDb = (v: number) => Math.max(-60, 10 * Math.log10(Math.max(v, 1e-12)))

/** Input u (AR(1) with correlation a, unit variance) and the noisy desired output d of one run, drawn in order. */
function draw(g: Generator, a: number, steps: number, system: (n: number) => readonly number[]) {
  const u: number[] = []
  const d: number[] = []
  let prev = item(g.normal([]))
  for (let n = 0; n < steps; n++) {
    prev = a * prev + Math.sqrt(1 - a * a) * item(g.normal([]))
    u.push(prev)
    const h = system(n)
    d.push(h.reduce((s, hk, k) => s + hk * (u[n - k] ?? 0), 0) + Math.sqrt(NOISE) * item(g.normal([])))
  }
  return { u, d }
}

/**
 * LMS identifying an unknown 8-tap FIR system from its input and noisy output. The input is AR(1) with correlation a,
 * scaled to unit variance, so a controls the eigenvalue spread of R and the speed of the slowest mode.
 */
export function LmsConvergence() {
  const { values, set } = useParams({ logMu: -1.6, corr: 0, seed: 1 })
  const tokens = useTokens()
  const mu = 10 ** values.logMu

  const r = useMemo(() => {
    const a = values.corr
    // Unit-variance AR(1) autocorrelation R[i][j] = a^|i − j| and its extreme eigenvalues.
    const eigenvalues = toFlat(eigvalsh(toeplitz(Array.from({ length: M }, (_, k) => a ** k))))
    const max = Math.max(...eigenvalues)
    const min = Math.min(...eigenvalues)
    const mse = new Array<number>(STEPS).fill(0)
    const devSq = new Array<number>(STEPS).fill(0)
    let diverged = false
    for (let run = 0; run < RUNS && !diverged; run++) {
      const { u, d } = draw(new Generator(keyFromPath(0, 1000 * values.seed + run)), a, STEPS, () => UNKNOWN)
      // Step n of the LMS run has filtered sample n - 1: its error and the weights after the update.
      for (const { t, state } of iterate(adaptiveFilterAlgorithm('lms', u, d, { taps: M, mu }), { maxSteps: STEPS })) {
        if (t === 0) continue
        const n = t - 1
        const e = state.e[n]
        if (!Number.isFinite(e) || Math.abs(e) > 1e6) {
          diverged = true
          break
        }
        mse[n] += (e * e) / RUNS
        devSq[n] += state.w.reduce((s, wk, k) => s + (wk - UNKNOWN[k]) ** 2, 0) / RUNS
      }
    }
    const trR = M // unit-variance input: tr R = M σ_u²
    return {
      mse: mse.map(clampDb),
      devSq: devSq.map(clampDb),
      max,
      min,
      diverged,
      misadjustment: (mu * trR) / 2,
      bound: 2 / max,
      trBound: 2 / trR,
    }
  }, [mu, values.corr, values.seed])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'mean-squared error (dB)', x: T, y: r.mse, colour: tokens.tab0 },
            { name: 'weight error $\\|w - w^\\circ\\|^2$ (dB)', x: T, y: r.devSq, colour: tokens.tab1 },
            {
              name: 'noise floor $\\sigma_v^2$',
              x: [0, STEPS],
              y: [clampDb(NOISE), clampDb(NOISE)],
              colour: tokens.tab2,
              dash: 'dashed',
            },
          ]),
        ],
        { figure: fig, x: { label: 'iteration $n$', limits: [0, STEPS] }, y: { label: 'dB', limits: [-60, 10] } },
      ),
    [r, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="LMS system identification"
      caption="An 8-tap LMS filter learns an unknown 8-tap system from white or correlated input, averaged over 20 runs. The error falls towards the noise floor $\sigma_v^2 = -20$ dB; the gap that remains is the excess error from gradient noise, about $\mu \operatorname{tr} R / 2$ of the floor. Raise $\mu$ and convergence speeds up while the floor rises; past about $2/\operatorname{tr} R$ the filter diverges. Correlated input spreads the eigenvalues of $R$, and the slowest mode, set by $\lambda_{\min}$, dominates the tail."
      exportFormats={r.diverged ? [] : undefined}
      controls={
        <Controls>
          <NumberField
            label="$\log_{10}$ step size $\mu$"
            value={values.logMu}
            onChange={(v) => set({ logMu: v })}
            min={-3.5}
            max={-0.3}
            step={0.05}
          />
          <NumberField
            label="input correlation $a$"
            value={values.corr}
            onChange={(v) => set({ corr: v })}
            min={0}
            max={0.95}
            step={0.05}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={1} max={20} integer />
        </Controls>
      }
      readouts={[
        { label: '$\\mu$', value: formatNumber(mu) },
        { label: '$\\lambda_{\\max}$, $\\lambda_{\\min}$', value: `${formatNumber(r.max)}, ${formatNumber(r.min)}` },
        { label: 'mean bound $2/\\lambda_{\\max}$', value: formatNumber(r.bound) },
        { label: 'practical bound $2/\\operatorname{tr} R$', value: formatNumber(r.trBound) },
        {
          label: 'misadjustment $\\mu \\operatorname{tr} R / 2$',
          value: r.diverged ? 'diverged' : formatNumber(r.misadjustment),
        },
      ]}
    >
      {r.diverged ? (
        <div className="flex h-[300px] items-center justify-center rounded-md border border-dashed text-sm text-muted-foreground">
          The filter diverged: μ is too large for this input.
        </div>
      ) : (
        <ResponsiveChart aspect={2.4} narrowAspect={1.5} build={build} />
      )}
    </FigureFrame>
  )
}

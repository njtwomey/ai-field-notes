import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { isStationary } from 'omai-engine/timeseries'
import { minRootModulus, sampleAcf, samplePacf, simulateArma, theoreticalAcf, theoreticalPacf } from '../_shared/arma'

const H = 20
const LAGS = Array.from({ length: H }, (_, i) => i + 1)
const LAG_BINS = LAGS.flatMap((k) => [k - 0.4, k + 0.4])

/** An axis range that only grows. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** A correlogram: sample bars, theoretical points and the white-noise band. */
function correlogram(fig: Figure, t: Tokens, label: string, sample: number[], truth: number[] | null, band: number) {
  return cartesian(
    [
      histogram(LAGS, { bins: LAG_BINS, weights: sample, name: 'sample', colour: t.tab0, opacity: 1 }),
      ...(truth
        ? [points([{ name: 'theoretical', x: LAGS, y: truth, colour: t.fg, symbol: 'diamond', size: 9 }])]
        : []),
      lines([
        {
          name: '±1.96/√n',
          x: [0.5, H + 0.5, Number.NaN, 0.5, H + 0.5],
          y: [band, band, Number.NaN, -band, -band],
          colour: t.muted,
          dash: 'dashed',
        },
      ]),
    ],
    { figure: fig, x: { label: 'lag h', limits: [0.5, H + 0.5] }, y: { label, limits: [-1, 1] } },
  )
}

/** Sliders set an ARMA(2, 2) model; the figure shows a simulated path and its sample and theoretical ACF and PACF. */
export function ArmaExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ phi1: 0.6, phi2: 0, theta1: 0, theta2: 0, n: 200, seed: 1 })
  const { phi1, phi2, theta1, theta2, n, seed } = values

  const arModulus = minRootModulus(-phi1, -phi2)
  const maModulus = minRootModulus(theta1, theta2)
  const stationary = isStationary([phi1, phi2])
  const invertible = maModulus > 1

  const r = useMemo(() => {
    const phi = [phi1, phi2]
    const theta = [theta1, theta2]
    const x = simulateArma(phi, theta, n, seed)
    return {
      x,
      t: x.map((_, i) => i + 1),
      acf: sampleAcf(x, H).slice(1),
      pacf: samplePacf(x, H),
      trueAcf: stationary ? theoreticalAcf(phi, theta, H).slice(1) : null,
      truePacf: stationary ? theoreticalPacf(phi, theta, H) : null,
    }
  }, [phi1, phi2, theta1, theta2, n, seed, stationary])

  const band = 1.96 / Math.sqrt(n)
  const xRange = useHeldRange([1, n])
  const yRange = useHeldRange(niceRange(padRange(extentOf(r.x) ?? [-1, 1], 0.04)))

  const buildPath = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'x_t', x: r.t, y: r.x, colour: t.tab0 }])], {
        figure: fig,
        x: { label: 't', limits: xRange },
        y: { label: 'x_t', limits: yRange },
      }),
    [r, t, xRange, yRange],
  )
  const buildAcf = useCallback((fig: Figure) => correlogram(fig, t, 'ACF', r.acf, r.trueAcf, band), [r, t, band])
  const buildPacf = useCallback((fig: Figure) => correlogram(fig, t, 'PACF', r.pacf, r.truePacf, band), [r, t, band])

  const field = (label: string, value: number, onChange: (v: number) => void, min: number, max: number) => (
    <NumberField label={label} value={value} onChange={onChange} min={min} max={max} step={0.05} />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="ARMA(2, 2) explorer"
      controls={
        <>
          {field('φ₁', phi1, (v) => set({ phi1: v }), -1.9, 1.9)}
          {field('φ₂', phi2, (v) => set({ phi2: v }), -0.95, 0.95)}
          {field('θ₁', theta1, (v) => set({ theta1: v }), -1.5, 1.5)}
          {field('θ₂', theta2, (v) => set({ theta2: v }), -0.95, 0.95)}
          <NumberField
            label="length n"
            value={n}
            onChange={(v) => set({ n: v })}
            min={50}
            max={1000}
            step={50}
            integer
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={30} step={1} integer />
        </>
      }
      readouts={[
        {
          label: 'smallest AR root modulus',
          value: `${Number.isFinite(arModulus) ? formatNumber(arModulus) : '∞'} (${stationary ? 'stationary' : 'not stationary'})`,
        },
        {
          label: 'smallest MA root modulus',
          value: `${Number.isFinite(maModulus) ? formatNumber(maModulus) : '∞'} (${invertible ? 'invertible' : 'not invertible'})`,
        },
      ]}
      caption="The sliders set x_t = φ₁x_{t−1} + φ₂x_{t−2} + ε_t + θ₁ε_{t−1} + θ₂ε_{t−2} with unit-variance Gaussian noise. Bars are the sample ACF and PACF of the simulated path; dots are the model's theoretical values; dashed lines are the ±1.96/√n band for white noise. With θ₁ = θ₂ = 0 (pure AR) the PACF cuts off after the last non-zero φ. With φ₁ = φ₂ = 0 (pure MA) the ACF cuts off after the last non-zero θ. A mixed model tails off in both. Outside the stationarity region the path explodes and the theoretical values are undefined."
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildPath} />
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={350 / 220} build={buildAcf} />
          <ResponsiveChart className="min-w-0" aspect={350 / 220} build={buildPacf} />
        </div>
      </div>
    </FigureFrame>
  )
}

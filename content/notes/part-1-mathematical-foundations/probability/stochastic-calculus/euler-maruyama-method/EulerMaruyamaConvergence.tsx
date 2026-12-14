import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { joinPaths } from '../_shared/sde'
import { logNormal } from 'omai-engine/dists'
import { Generator } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

/** Geometric Brownian motion dX = μX dt + σX dW on [0, 1] from X₀ = 1; exact solution exp((μ − σ²/2)t + σW_t). */
const MU = 1
const SIGMA = 0.8
const PATHS = 2000
const FINE = 256
const XS = toFlat(linspace(0.02, 8, 200))

/** The exact law of X₁: log-normal with log-mean μ − σ²/2 and log-sd σ. */
const LOGNORMAL_DENSITY = toFlat(logNormal(MU - SIGMA ** 2 / 2, SIGMA).prob(XS))

export function EulerMaruyamaConvergence() {
  const tk = useTokens()
  const { values: state, set } = useParams({ k: 2, shown: 4 })
  const n = 2 ** state.k

  // One set of fine Brownian increments per path; coarser grids sum them, so every step size sees the same noise.
  const dW = useMemo(() => {
    const rs = new Generator(17)
    const sd = Math.sqrt(1 / FINE)
    return Array.from({ length: PATHS }, () => Float64Array.from({ length: FINE }, () => sd * item(rs.normal([]))))
  }, [])

  const exactPaths = useMemo(
    () =>
      dW.slice(0, state.shown).map((inc) => {
        const x = [0]
        const y = [1]
        let w = 0
        for (let j = 0; j < FINE; j++) {
          w += inc[j]
          const t = (j + 1) / FINE
          x.push(t)
          y.push(Math.exp((MU - SIGMA ** 2 / 2) * t + SIGMA * w))
        }
        return { x, y }
      }),
    [dW, state.shown],
  )

  // The error statistics always use all 2,000 paths; only the drawn subset depends on the paths slider.
  const result = useMemo(() => {
    const h = 1 / n
    const stride = FINE / n
    const finals = new Float64Array(PATHS)
    let strong = 0
    for (let i = 0; i < PATHS; i++) {
      let x = 1
      let w = 0
      for (let s = 0; s < n; s++) {
        let inc = 0
        for (let j = s * stride; j < (s + 1) * stride; j++) inc += dW[i][j]
        x = x * (1 + MU * h + SIGMA * inc)
        w += inc
      }
      finals[i] = x
      strong += Math.abs(x - Math.exp(MU - SIGMA ** 2 / 2 + SIGMA * w))
    }
    return { finals, strong: strong / PATHS, weak: Math.abs((1 + MU * h) ** n - Math.exp(MU)) }
  }, [dW, n])

  const eulerPaths = useMemo(() => {
    const h = 1 / n
    const stride = FINE / n
    return dW.slice(0, state.shown).map((inc) => {
      let x = 1
      const px = [0]
      const py = [1]
      for (let s = 0; s < n; s++) {
        let dw = 0
        for (let j = s * stride; j < (s + 1) * stride; j++) dw += inc[j]
        x = x * (1 + MU * h + SIGMA * dw)
        px.push((s + 1) * h)
        py.push(x)
      }
      return { x: px, y: py }
    })
  }, [dW, n, state.shown])

  const pathCurves = useMemo(() => {
    const thin = (n: number) => (n > 1 ? { width: 1, opacity: 0.45 } : {})
    return [
      {
        name: 'exact paths',
        ...joinPaths(exactPaths),
        colour: tk.muted,
        width: 1,
        opacity: exactPaths.length > 1 ? 0.45 : 0.7,
      },
      {
        name: `Euler–Maruyama, ${n} step${n > 1 ? 's' : ''}`,
        ...joinPaths(eulerPaths),
        colour: tk.tab0,
        ...thin(eulerPaths.length),
      },
    ]
  }, [exactPaths, eulerPaths, n, tk])

  const histLayers = useMemo(() => {
    const finals = Array.from(result.finals)
    // Scaled by all the paths, so values of X₁ beyond 8 still count in the total.
    const weight = 40 / (finals.length * 8)
    return [
      histogram(finals, {
        bins: 40,
        range: [0, 8],
        weights: finals.map(() => weight),
        name: 'Euler–Maruyama $X_1$',
        colour: tk.tab0,
      }),
      lines([{ name: 'exact log-normal law', x: XS, y: LOGNORMAL_DENSITY, colour: tk.fg }]),
    ]
  }, [result, tk])

  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian([lines(pathCurves)], {
        figure: fig,
        x: { label: '$t$', limits: [0, 1] },
        y: { label: '$X_t$', limits: [0, 8] },
      }),
    [pathCurves],
  )
  const buildHist = useCallback(
    (fig: Figure) =>
      cartesian(histLayers, {
        figure: fig,
        x: { label: '$X_1$', limits: [0, 8] },
        y: { label: 'density', limits: [0, 0.6] },
      }),
    [histLayers],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Euler–Maruyama converges as the step shrinks"
      caption="Geometric Brownian motion $dX = X\,dt + 0.8 X\,dW$ from $X_0 = 1$, simulated with $2^k$ Euler–Maruyama steps on $[0, 1]$. Every step size uses the same Brownian paths, so the simulated and exact paths can be compared one by one (top; the paths field sets how many pairs are drawn, as light lines when there are several). The histogram and the strong error always use all 2,000 simulated paths; the histogram of $X_1$ approaches the exact log-normal law (bottom). The path error halves only every two halvings of the step (strong order $\frac{1}{2}$); the error in the mean halves with every halving (weak order 1)."
      controls={
        <>
          <NumberField
            label="$k$ ($2^k$ steps)"
            value={state.k}
            onChange={(v) => set({ k: v })}
            min={0}
            max={8}
            step={1}
            integer
          />
          <NumberField
            label="paths"
            value={state.shown}
            onChange={(v) => set({ shown: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'step $h$', value: formatNumber(1 / n) },
        { label: 'strong error $\\mathbb{E}|\\hat{X}_1 - X_1|$', value: formatNumber(result.strong) },
        { label: 'weak error $|\\mathbb{E} \\hat{X}_1 - \\mathbb{E} X_1|$', value: formatNumber(result.weak) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.8} build={buildPaths} />
        <ResponsiveChart aspect={720 / 220} narrowAspect={2} build={buildHist} />
      </div>
    </FigureFrame>
  )
}

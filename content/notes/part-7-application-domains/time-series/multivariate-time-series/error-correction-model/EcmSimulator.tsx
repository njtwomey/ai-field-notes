import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const T = 300
const TIMES = Array.from({ length: T }, (_, i) => i)

/** Several series over TIMES as one curve broken by NaN, so they share one legend entry. */
const joined = (ys: number[][]) => ({
  x: ys.flatMap((_, k) => (k === 0 ? TIMES : [Number.NaN, ...TIMES])),
  y: ys.flatMap((y, k) => (k === 0 ? y : [Number.NaN, ...y])),
})

export function EcmSimulator() {
  const tk = useTokens()
  const { values: state, set } = useParams({ alphaY: -0.2, alphaX: 0, count: 10, seed: 4 })

  // Draw k has its own stream, so adding draws leaves the existing ones unchanged. Draw 0 is the pair plotted above.
  const sims = useMemo(
    () =>
      Array.from({ length: state.count }, (_, k) => {
        const g = new Generator(keyFromPath(0, state.seed * 1000 + k))
        const x = [0]
        const y = [0]
        for (let t = 1; t < T; t++) {
          // Equilibrium y = x. A positive gap pulls y down (alpha_y < 0) and pushes x up (alpha_x > 0).
          const gap = y[t - 1] - x[t - 1]
          x.push(x[t - 1] + state.alphaX * gap + item(g.normal([])))
          y.push(y[t - 1] + state.alphaY * gap + item(g.normal([])))
        }
        return { x, y, gap: y.map((v, i) => v - x[i]) }
      }),
    [state.alphaY, state.alphaX, state.seed, state.count],
  )

  const charts = useMemo(() => {
    const [sim, ...others] = sims
    // The gap is an AR(1) with coefficient ρ and shock variance 2, from 0: var_t = ρ² var_{t−1} + 2.
    const rho = 1 + state.alphaY - state.alphaX
    const band: number[] = [0]
    for (let i = 1; i < T; i++) band.push(Math.sqrt(rho * rho * band[i - 1] ** 2 + 2))
    return {
      sim,
      others: others.length > 0 ? joined(others.map((o) => o.gap)) : null,
      bands: joined([band.map((v) => 2 * v), band.map((v) => -2 * v)]),
      bandYs: band.flatMap((v) => [2 * v, -2 * v]),
    }
  }, [sims, state.alphaY, state.alphaX])

  // The gap follows an AR(1): z_t = (1 + alpha_y - alpha_x) z_{t-1} + noise.
  const root = 1 + state.alphaY - state.alphaX
  const stable = Math.abs(root) < 1
  const halfLife = !stable
    ? 'never'
    : root <= 0
      ? 'under 1 step'
      : `${formatNumber(Math.log(0.5) / Math.log(root))} steps`

  const levelRange = useHeldRange(niceRange(padRange(extentOf([...charts.sim.x, ...charts.sim.y]) ?? [-1, 1], 0.04)))
  const gapRange = useHeldRange(
    niceRange(padRange(extentOf([...sims.flatMap((s) => s.gap), ...charts.bandYs]) ?? [-1, 1], 0.04)),
  )
  const buildLevels = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$x_t$', x: TIMES, y: charts.sim.x, colour: tk.tab0, width: 2 },
            { name: '$y_t$', x: TIMES, y: charts.sim.y, colour: tk.tab1, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: '$t$', limits: [0, T - 1] }, y: { label: 'level', limits: levelRange } },
      ),
    [charts, tk, levelRange],
  )
  const buildGap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(charts.others
              ? [{ name: 'gaps of further draws', ...charts.others, colour: tk.tab2, width: 1, opacity: 0.45 }]
              : []),
            { name: 'gap $y_t - x_t$', x: TIMES, y: charts.sim.gap, colour: tk.tab2, width: 2 },
            { name: '$\\pm 2$ sd of the gap', ...charts.bands, colour: tk.tab3, width: 2, dash: 'dashed' as const },
            {
              name: 'equilibrium',
              x: [0, T - 1],
              y: [0, 0],
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed' as const,
            },
          ]),
        ],
        { figure: fig, x: { label: '$t$', limits: [0, T - 1] }, y: { label: 'gap', limits: gapRange } },
      ),
    [charts, tk, gapRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Error correction between two random walks"
      caption="Both series take a Gaussian step each period. In addition, $y$ corrects by $\alpha_y$ times the previous gap $y - x$, and $x$ by $\alpha_x$ times the same gap. With $\alpha_y = \alpha_x = 0$ the two are independent random walks and drift apart. With any correction the gap is stationary, so the series are cointegrated with $\beta = 1$: they wander together. The gap follows an AR(1) with coefficient $1 + \alpha_y - \alpha_x$, so either series, or both, can do the correcting. The lower panel repeats the simulation: the bold line is the gap of the pair above, the light lines are the gaps of further independent draws (the draws slider sets how many), and the dashed curves are $\pm 2$ standard deviations of the gap. When $|1 + \alpha_y - \alpha_x| < 1$ the band levels off; otherwise it widens as $\sqrt{t}$."
      controls={
        <>
          <NumberField
            label="adjustment of $y$, $\alpha_y$"
            value={state.alphaY}
            onChange={(v) => set({ alphaY: v })}
            min={-1}
            max={0}
            step={0.05}
            format={(v) => v.toFixed(2)}
          />
          <NumberField
            label="adjustment of $x$, $\alpha_x$"
            value={state.alphaX}
            onChange={(v) => set({ alphaX: v })}
            min={0}
            max={1}
            step={0.05}
            format={(v) => v.toFixed(2)}
          />
          <NumberField
            label="draws"
            value={state.count}
            onChange={(v) => set({ count: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={30}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'AR coefficient of the gap', value: formatNumber(root) },
        { label: 'half-life of a deviation', value: halfLife },
        { label: 'cointegrated', value: stable ? 'yes' : 'no' },
      ]}
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.6} build={buildLevels} />
        <ResponsiveChart aspect={720 / 160} narrowAspect={2.4} build={buildGap} />
      </div>
    </FigureFrame>
  )
}

import { useCallback, useMemo } from 'react'
import { band, cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { betaHpd, betaPdf, betaQuantile } from '../_shared/beta'
import { linspace, toFlat } from 'omai-engine/tensor'

const GRID = toFlat(linspace(0.0005, 0.9995, 500))

/**
 * Posterior Beta(1 + k, 1 + n − k) from a uniform prior. The equal-tailed interval cuts α/2 from each tail; the HPD
 * interval is the shortest interval with the same mass, and its endpoints have equal density.
 */
export function IntervalCompare() {
  const tk = useTokens()
  // The bound of k is the largest n; a k above the current n is read as k = n.
  const { values: state, set } = useParams({ n: 12, level: 0.95, k: 1 })
  const k = state.k

  const r = useMemo(() => {
    const kk = Math.min(k, state.n)
    const a = 1 + kk
    const b = 1 + state.n - kk
    const et: [number, number] = [betaQuantile((1 - state.level) / 2, a, b), betaQuantile((1 + state.level) / 2, a, b)]
    const hpd = betaHpd(a, b, state.level)
    const dens = GRID.map((x) => betaPdf(x, a, b))
    const top = Math.max(...dens)
    const cut = Math.min(betaPdf(Math.max(hpd[0], 1e-6), a, b), betaPdf(Math.min(hpd[1], 1 - 1e-6), a, b))
    const layers = [
      band([
        {
          name: `${Math.round(100 * state.level)}% HPD interval`,
          x: GRID,
          lower: GRID.map(() => 0),
          upper: GRID.map((x, i) => (x >= hpd[0] && x <= hpd[1] ? dens[i] : NaN)),
          colour: tk.tab0,
          opacity: 0.25,
        },
      ]),
      lines([
        { name: 'posterior density', x: GRID, y: dens, colour: tk.fg },
        {
          name: 'equal-tailed interval',
          x: [et[0], et[0], NaN, et[1], et[1]],
          y: [0, top * 1.05, NaN, 0, top * 1.05],
          colour: tk.tab1,
          dash: 'dashed',
        },
        { name: 'HPD density level', x: [0, 1], y: [cut, cut], colour: tk.muted, width: 1, opacity: 0.7 },
      ]),
    ]
    return { et, hpd, layers, top, kk }
  }, [state.n, k, state.level, tk])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(r.layers, {
        figure: fig,
        x: { label: 'success probability θ', limits: [0, 1] },
        y: { label: 'posterior density', limits: [0, r.top * 1.08] },
      }),
    [r],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Equal-tailed and highest-density intervals"
      caption="Posterior for a success probability after $k$ successes in $n$ trials with a uniform prior. The shaded region is the HPD interval: every point inside has higher density than every point outside, and its two ends sit on the same density level (grey line). The dashed lines mark the equal-tailed interval, which cuts equal probability from each tail. The two agree for a symmetric posterior ($k = n/2$) and differ most when $k$ is near 0 or $n$."
      controls={
        <>
          <NumberField
            label="trials n"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={1}
            max={60}
            step={1}
            integer
          />
          <NumberField
            label="credible level"
            value={state.level}
            onChange={(v) => set({ level: v })}
            min={0.5}
            max={0.99}
            step={0.01}
            format={(v) => `${Math.round(100 * v)}%`}
          />
          <NumberField
            label="successes k (at most n)"
            value={state.k}
            onChange={(v) => set({ k: v })}
            min={0}
            max={60}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'successes', value: `${r.kk} of ${state.n}` },
        {
          label: 'equal-tailed',
          value: `[${formatNumber(r.et[0])}, ${formatNumber(r.et[1])}], width ${formatNumber(r.et[1] - r.et[0])}`,
        },
        {
          label: 'HPD',
          value: `[${formatNumber(r.hpd[0])}, ${formatNumber(r.hpd[1])}], width ${formatNumber(r.hpd[1] - r.hpd[0])}`,
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}

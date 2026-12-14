import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { zeroRange } from '../../_shared/figure-helpers'
import { ndtr } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'

/**
 * Explore-then-commit on two unit-variance Gaussian arms with gap Δ: the exact expected regret
 * mΔ + (T − 2m)Δ Φ(−Δ√(m/2)) and the Hoeffding-style bound mΔ + (T − 2m)Δ exp(−mΔ²/4), as functions of the number
 * m of exploration pulls per arm.
 */
export function EtcTradeoff() {
  const t = useTokens()
  // m is at most T/2; a larger value is read as T/2.
  const { values, set } = useParams({ gap: 0.2, T: 10000, m: 50 })
  const { gap, T } = values
  const mMax = Math.floor(T / 2)
  const mNow = Math.min(values.m, mMax)

  const curves = useMemo(() => {
    const d = gap
    const ms: number[] = []
    const step = Math.max(1, Math.floor(mMax / 400))
    for (let v = 1; v <= mMax; v += step) ms.push(v)
    const exact = (v: number) => v * d + (T - 2 * v) * d * item(ndtr(-d * Math.sqrt(v / 2)))
    const bound = (v: number) => v * d + (T - 2 * v) * d * Math.exp((-v * d * d) / 4)
    let best = 1
    for (let v = 1; v <= mMax; v++) if (exact(v) < exact(best)) best = v
    const formula = Math.min(mMax, Math.max(1, Math.ceil((4 / (d * d)) * Math.log((T * d * d) / 4))))
    return { ms, exact, bound, best, formula, exactY: ms.map(exact), boundY: ms.map(bound) }
  }, [gap, T, mMax])
  const wrong = item(ndtr(-gap * Math.sqrt(mNow / 2)))

  const yRange = useHeldRange(zeroRange([...curves.exactY, ...curves.boundY, 0, mMax * gap]))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'exact expected regret', x: curves.ms, y: curves.exactY, colour: t.tab0, width: 2 },
            { name: 'upper bound', x: curves.ms, y: curves.boundY, colour: t.tab1, dash: 'dashed', width: 2 },
            {
              name: 'exploration cost $m\\Delta$',
              x: [0, mMax],
              y: [0, mMax * gap],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
            },
          ]),
          points([
            { name: 'chosen $m$', x: [mNow], y: [curves.exact(mNow)], colour: t.fg, symbol: 'diamond', size: 10 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'exploration pulls per arm $m$', limits: [0, mMax] },
          y: { label: 'expected regret', limits: yRange },
        },
      ),
    [curves, mMax, gap, mNow, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How long to explore"
      caption="Two arms with unit-variance Gaussian rewards and gap $\Delta$. Explore-then-commit pulls each arm $m$ times, then commits for the remaining $T - 2m$ rounds to the arm with the higher sample mean. Drag the line labelled $m$, or type a value, to set $m$; the diamond marks the chosen $m$. Too little exploration commits to the wrong arm too often; too much wastes $m\Delta$ on the worse arm. The dashed curve is the bound used in the analysis, whose minimiser is the formula $m$."
      controls={
        <>
          <NumberField
            label="gap $\Delta$"
            value={gap}
            onChange={(v) => set({ gap: v })}
            min={0.02}
            max={1}
            step={0.01}
          />
          <NumberField
            label="horizon $T$"
            value={T}
            onChange={(v) => set({ T: v })}
            min={100}
            max={100000}
            integer
            log
            ladder={[100, 1000, 10000, 100000]}
          />
          <NumberField
            label="exploration pulls per arm $m$"
            value={values.m}
            onChange={(v) => set({ m: v })}
            min={1}
            max={50000}
            integer
            ladder={[10, 50, 200, 1000]}
          />
        </>
      }
      readouts={[
        { label: 'P(commit to the wrong arm)', value: formatNumber(wrong) },
        { label: 'regret at m', value: formatNumber(curves.exact(mNow)) },
        { label: 'best m', value: `${curves.best} (regret ${formatNumber(curves.exact(curves.best))})` },
        {
          label: 'formula $m = \\lceil 4 \\ln(T\\Delta^2/4)/\\Delta^2 \\rceil$',
          value: `${curves.formula} (regret ${formatNumber(curves.exact(curves.formula))})`,
        },
        { label: 'never exploring, TΔ/2', value: formatNumber((T * gap) / 2) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={mNow}
            onChange={(x) => set({ m: Math.max(1, Math.min(mMax, Math.round(x))) })}
            min={1}
            max={mMax}
            step={1}
            label="$m$"
          />
        }
      />
    </FigureFrame>
  )
}

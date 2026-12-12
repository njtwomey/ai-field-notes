import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines } from 'omai-render/charts'
import { type Figure, type Range, unionRange } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ndtr, ndtri, normalPdf } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

type Sides = 'two' | 'one'

const SIDES: { value: Sides; label: string }[] = [
  { value: 'two', label: 'two-sided' },
  { value: 'one', label: 'one-sided' },
]

const clampStep = (v: number, lo: number, hi: number, step: number, digits: number): number =>
  Math.min(hi, Math.max(lo, Number((Math.round(v / step) * step).toFixed(digits))))

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** A region under a density as a band from zero. */
const under = (r: { x: number[]; y: number[] }) => ({ x: r.x, lower: r.x.map(() => 0), upper: r.y })

/**
 * The z statistic under H₀ (centred at 0) and under H₁ (centred at δ√n/σ). Shaded: α, the rejection region under H₀,
 * and β, the acceptance region under H₁.
 */
export function PowerCurves() {
  const tokens = useTokens()
  const { values, set } = useParams({ effect: 0.4, n: 25, alpha: 0.05, sides: 'two' as Sides })
  const { effect, n, alpha, sides } = values

  const result = useMemo(() => {
    const shift = effect * Math.sqrt(n)
    const crit = item(ndtri(1 - (sides === 'two' ? alpha / 2 : alpha)))
    const lo = Math.min(-4, shift - 4)
    const hi = Math.max(4, shift + 4)
    const xs = toFlat(linspace(lo, hi, 400))
    const h0 = (x: number) => item(normalPdf(x))
    const h1 = (x: number) => item(normalPdf(x - shift))
    const region = (f: (x: number) => number, keep: (x: number) => boolean) => {
      const inside = xs.filter(keep)
      return { x: inside, y: inside.map(f) }
    }
    const reject = (x: number) => (sides === 'two' ? Math.abs(x) >= crit : x >= crit)
    const power =
      sides === 'two' ? 1 - item(ndtr(crit - shift)) + item(ndtr(-crit - shift)) : 1 - item(ndtr(crit - shift))
    // n giving 80% power for this effect: n = ((z_crit + z_0.8) / δ)².
    const needed = effect > 0 ? Math.ceil(((crit + item(ndtri(0.8))) / effect) ** 2) : Infinity
    const tails =
      sides === 'two' ? [region(h0, (x) => x <= -crit), region(h0, (x) => x >= crit)] : [region(h0, (x) => x >= crit)]
    return {
      h0: { x: xs, y: xs.map(h0) },
      h1: { x: xs, y: xs.map(h1) },
      tails,
      missed: region(h1, (x) => !reject(x)),
      power,
      crit,
      needed,
      shift,
      lo,
      hi,
    }
  }, [effect, n, alpha, sides])

  const xRange = useHeldRange([result.lo, result.hi])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band(
            [
              ...result.tails.map((t) => ({ name: 'α: false rejection', ...under(t), colour: tokens.tab0 })),
              { name: 'β: missed effect', ...under(result.missed), colour: tokens.tab1 },
            ].filter((b) => b.x.length > 1),
          ),
          lines([
            { name: 'Z under H₀', ...result.h0, colour: tokens.tab0 },
            { name: 'Z under H₁', ...result.h1, colour: tokens.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'z', limits: xRange }, y: { label: 'density', limits: [0, 0.45] } },
      ),
    [result, xRange, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="α, β and power"
      caption="The blue curve is the test statistic when there is no effect; the orange curve is the same statistic when the effect is real. Shaded blue: rejections that are false (α). Shaded orange: real effects the test misses (β). Power is 1 − β. Raise n or the effect: the curves separate and β shrinks. Lower α: the cut-off moves out and β grows. Drag the dashed lines to move the cut-off, which sets α, or the mean under H₁, which sets the effect."
      controls={
        <>
          <NumberField
            label="effect δ (standard deviations)"
            value={effect}
            onChange={(v) => set({ effect: v })}
            min={0}
            max={1.5}
            step={0.01}
          />
          <NumberField
            label="sample size n"
            value={n}
            onChange={(v) => set({ n: v })}
            min={2}
            max={200}
            step={1}
            integer
            ladder={[10, 25, 50, 100, 200]}
          />
          <NumberField
            label="significance level α"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.001}
            max={0.2}
            step={0.001}
          />
          <Choice label="test" value={sides} options={SIDES} onChange={(v) => set({ sides: v })} width="auto" />
        </>
      }
      readouts={[
        { label: 'critical value', value: formatNumber(result.crit) },
        { label: 'power 1 − β', value: `${(100 * result.power).toFixed(1)}%` },
        { label: 'β', value: `${(100 * (1 - result.power)).toFixed(1)}%` },
        { label: 'n for 80% power', value: Number.isFinite(result.needed) ? result.needed : '—' },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.4}
        build={build}
        overlay={
          <>
            {/* The cut-off maps back to α through the tail area beyond it; the H₁ mean δ√n maps back to the effect δ. */}
            <DraggableLine
              axis="x"
              value={result.crit}
              onChange={(c) =>
                set({
                  alpha: clampStep(
                    sides === 'two' ? 2 * (1 - item(ndtr(Math.abs(c)))) : 1 - item(ndtr(c)),
                    0.001,
                    0.2,
                    0.001,
                    3,
                  ),
                })
              }
              label="critical value"
            />
            <DraggableLine
              axis="x"
              value={result.shift}
              onChange={(m) => set({ effect: clampStep(m / Math.sqrt(n), 0, 1.5, 0.01, 2) })}
              min={0}
              max={1.5 * Math.sqrt(n)}
              label="H₁ mean"
            />
          </>
        }
      />
    </FigureFrame>
  )
}

import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range } from 'omai-render/figure'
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
import { arcCounts, idealArcCurve } from 'omai-engine/timeseries'
import { correctedArcCurve, selfJoin } from '../_shared/matrix-profile'
import { regimeChange } from '../_shared/synthetic'

const N = 600
const TIMES = Array.from({ length: N }, (_, i) => i)

const fitted = (values: Iterable<number>): Range => niceRange(padRange(extentOf([...values]) ?? [-1, 1], 0.04))

/**
 * FLUSS on two regimes. Every subsequence points to its nearest neighbour; arcs rarely cross the boundary between
 * regimes, so the corrected arc curve (arc count over its expectation under no structure) dips there.
 */
export function ArcCurveFigure() {
  const tk = useTokens()
  const { values, set } = useParams({ change: 300, m: 40, seed: 1 })
  const { change, m, seed } = values

  const r = useMemo(() => {
    const x = regimeChange(N, change, seed)
    const { index } = selfJoin(x, m)
    const cac = Array.from(correctedArcCurve(index, m))
    let best = 0
    cac.forEach((v, i) => {
      if (v < cac[best]) best = i
    })
    // Raw arc counts and the idealised parabola 2(i + 1)(n − 1 − i)/n, for the middle panel: omai's, the two parts of
    // the corrected arc curve above.
    const arcs = Array.from(arcCounts(index))
    const ideal = Array.from(idealArcCurve(index.length))
    return { x, cac, best, arcs, ideal, idx: arcs.map((_, i) => i) }
  }, [change, m, seed])

  const yRange = useHeldRange(fitted(r.x))
  const arcRange = useHeldRange(fitted([0, ...r.arcs, ...r.ideal]))
  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'regime A', x: TIMES.slice(0, change), y: r.x.slice(0, change), colour: tk.tab0, width: 2 },
            { name: 'regime B', x: TIMES.slice(change), y: r.x.slice(change), colour: tk.tab1, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'time', limits: [0, N - 1] }, y: { label: '$x$', limits: yRange } },
      ),
    [r, change, tk, yRange],
  )
  const buildArcs = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'arc count AC', x: r.idx, y: r.arcs, colour: tk.tab0, width: 2 },
            {
              name: 'idealised arc curve 2i(n − i)/n',
              x: r.idx,
              y: r.ideal,
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'position $i$', limits: [0, N - 1] },
          y: { label: 'arcs over $i$', limits: [0, arcRange[1]] },
        },
      ),
    [r, tk, arcRange],
  )
  const buildCac = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'corrected arc curve CAC', x: r.idx, y: r.cac, colour: tk.tab2, width: 2 }]),
          points([{ name: 'minimum', x: [r.best], y: [r.cac[r.best]], colour: tk.fg, size: 9 }]),
        ],
        { figure: fig, x: { label: 'position $i$', limits: [0, N - 1] }, y: { label: 'CAC', limits: [0, 1] } },
      ),
    [r, tk],
  )
  const setChange = (v: number) => set({ change: Math.round(Math.min(480, Math.max(120, v))) })

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The arc curve dips at a regime change"
      caption="Top: normal heartbeat-like beats, then beats of a different shape from the change point on (drag it). Every length-$m$ subsequence draws an arc to its nearest neighbour in the matrix profile index. Middle: the number of arcs passing over each position, against the parabola expected when neighbours are placed at random. Bottom: the corrected arc curve, the ratio of the two capped at 1, with the first and last $m$ positions set to 1. Subsequences within one regime point inside that regime, so almost no arc crosses the boundary and the curve falls to about 0 there. The minimum lands within one subsequence length before the change, at the subsequences that straddle it."
      controls={
        <>
          <NumberField label="change point" value={change} onChange={setChange} min={120} max={480} step={1} integer />
          <NumberField
            label="subsequence length $m$"
            value={m}
            onChange={(v) => set({ m: v })}
            min={16}
            max={80}
            step={4}
            integer
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />
        </>
      }
      readouts={[
        { label: 'true change', value: String(change) },
        { label: 'CAC minimum at', value: String(r.best) },
        { label: 'CAC there', value: formatNumber(r.cac[r.best]) },
      ]}
    >
      <div className="space-y-4">
        <ResponsiveChart
          aspect={720 / 180}
          narrowAspect={2.2}
          build={buildSeries}
          overlay={
            <DraggableLine
              colour={tk.tab3}
              axis="x"
              value={change}
              onChange={setChange}
              min={120}
              max={480}
              step={1}
              label="change"
            />
          }
        />
        <ResponsiveChart aspect={720 / 180} narrowAspect={2.2} build={buildArcs} />
        <ResponsiveChart aspect={720 / 180} narrowAspect={2.2} build={buildCac} />
      </div>
    </FigureFrame>
  )
}

import { useCallback, useMemo } from 'react'
import { cartesian, lines, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { BOUNDARIES } from './boundaries'
import { Generator, keyFromPath } from 'omai-engine/random'
import { ndtri } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'
import { THIN, zeroRange } from '../../_shared/figure-helpers'

type Design = 'naive' | 'pocock' | 'obf'
type Alpha = '0.01' | '0.05' | '0.1'

const EXPERIMENTS = 2000
const Y = 5
const ALPHAS: { value: Alpha; label: string }[] = [
  { value: '0.01', label: '0.01' },
  { value: '0.05', label: '0.05' },
  { value: '0.1', label: '0.10' },
]
const DESIGNS: { value: Design; label: string }[] = [
  { value: 'naive', label: 'stop at first $p < \\alpha$' },
  { value: 'pocock', label: 'Pocock' },
  { value: 'obf', label: "O'Brien–Fleming" },
]

/** The critical value for |Z| at look j of K. */
function boundary(design: Design, alpha: string, K: number, j: number): number {
  const z = item(ndtri(1 - Number(alpha) / 2))
  if (design === 'naive' || K === 1) return z
  const table = BOUNDARIES[alpha]
  return design === 'pocock' ? table.pocock[K - 1] : table.obf[K - 1] * Math.sqrt(K / j)
}

/**
 * A/A experiments, where nothing differs between the arms, analysed after each of K equally sized batches. The
 * running z-statistic wanders; stopping the first time it crosses the fixed-sample threshold inflates the
 * false-positive rate. Group-sequential boundaries widen the threshold so that the overall rate stays at α.
 */
export function Peeking() {
  const t = useTokens()
  const { values, set } = useParams({
    looks: 10,
    alpha: '0.05' as Alpha,
    design: 'naive' as Design,
    drawn: 40,
    seed: 1,
  })
  const { looks: K, alpha, design, drawn, seed } = values

  // Z_j = S_j / √j, where S_j sums j independent N(0, 1) batch statistics: equal information per look.
  const paths = useMemo(() => {
    const g = new Generator(keyFromPath(0, seed * 1000 + K))
    return Array.from({ length: EXPERIMENTS }, () => {
      let s = 0
      return Array.from({ length: K }, (_, i) => {
        s += item(g.normal([]))
        return s / Math.sqrt(i + 1)
      })
    })
  }, [K, seed])

  const r = useMemo(() => {
    const bounds = Array.from({ length: K }, (_, i) => boundary(design, alpha, K, i + 1))
    const firstCross = paths.map((z) => z.findIndex((v, i) => Math.abs(v) >= bounds[i]))
    const cumulative = bounds.map((_, j) => firstCross.filter((c) => c >= 0 && c <= j).length / EXPERIMENTS)
    return { bounds, firstCross, cumulative }
  }, [paths, design, alpha, K])

  // The first experiments of the simulated 2000 are drawn, so the count changes only the picture, never the rate.
  // Paths stop at the look where they cross. Each group is one series, with paths separated by NaN breaks.
  const drawnPaths = useMemo(() => {
    const kept = { x: [] as number[], y: [] as number[] }
    const crossed = { x: [] as number[], y: [] as number[] }
    paths.slice(0, drawn).forEach((z, e) => {
      const hit = r.firstCross[e] >= 0
      const stop = hit ? r.firstCross[e] : K - 1
      const target = hit ? crossed : kept
      // Every path starts from z = 0 before any data.
      target.x.push(0, ...z.slice(0, stop + 1).map((_, i) => i + 1), NaN)
      target.y.push(0, ...z.slice(0, stop + 1), NaN)
    })
    return { kept, crossed }
  }, [paths, r.firstCross, drawn, K])

  const lookAxis = useMemo(() => Array.from({ length: K }, (_, i) => i + 1), [K])
  const exactNaive = BOUNDARIES[alpha].naive
  const final = r.cumulative[K - 1]
  const exact = design === 'naive' ? exactNaive[K - 1] : Number(alpha)

  const buildPaths = useCallback(
    (fig: Figure) => {
      const many = drawn > 1
      const edge = (sign: number) => r.bounds.map((b) => sign * Math.min(b, Y + 1))
      const thin = many ? THIN : { width: 2 }
      return cartesian(
        [
          lines([
            { name: 'ran to the end', x: drawnPaths.kept.x, y: drawnPaths.kept.y, colour: t.tab0, ...thin },
            {
              name: 'stopped: false positive',
              x: drawnPaths.crossed.x,
              y: drawnPaths.crossed.y,
              colour: t.tab1,
              ...thin,
            },
            {
              name: 'boundary',
              x: [...lookAxis, NaN, ...lookAxis],
              y: [...edge(1), NaN, ...edge(-1)],
              colour: t.tab2,
              dash: 'dashed',
              width: 2,
            },
          ]),
        ],
        { figure: fig, x: { label: 'look', limits: [0, K] }, y: { label: '$z$-statistic', limits: [-Y, Y] } },
      )
    },
    [drawn, r.bounds, drawnPaths, lookAxis, K, t],
  )

  const rateX = useHeldRange(fitRange([1, Math.max(K, 2)], [0, 1], 0.04))
  const rateY = useHeldRange(zeroRange([...r.cumulative, Number(alpha)]))
  const buildRate = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [{ name: 'simulated', x: lookAxis, y: r.cumulative, colour: t.tab1, width: 2 }]
      if (design === 'naive')
        curves.push({ name: 'exact', x: lookAxis, y: exactNaive.slice(0, K), colour: t.tab0, dash: 'dashed', width: 2 })
      curves.push({
        name: '$\\alpha$',
        x: [1, Math.max(K, 2)],
        y: [Number(alpha), Number(alpha)],
        colour: t.tab2,
        dash: 'dashed',
        width: 2,
      })
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'look', limits: rateX },
        y: { label: '$P$(false positive by this look)', limits: rateY },
      })
    },
    [lookAxis, r.cumulative, design, exactNaive, K, alpha, rateX, rateY, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Peeking at an A/A test"
      caption="Each light line is one A/A experiment: both arms are identical, so any significant result is a false positive. The $z$-statistic is recomputed after each of $K$ equal batches, and the experiment stops at the first look where it crosses the dashed boundary; stopped experiments are drawn in orange, the others in blue. The lines are the first of 2000 simulated experiments, and the paths slider sets how many are drawn, not how many are simulated. With the fixed-sample threshold at every look, the chance of stopping somewhere grows with $K$, far above $\alpha$. Pocock's boundary raises the threshold equally at every look; O'Brien–Fleming's starts very high and falls to about the fixed-sample value at the end. Both hold the overall false-positive rate at $\alpha$."
      controls={
        <>
          <NumberField
            label="looks $K$"
            value={K}
            onChange={(v) => set({ looks: v })}
            min={1}
            max={100}
            step={1}
            integer
          />
          <Choice label="$\alpha$" value={alpha} options={ALPHAS} onChange={(v) => set({ alpha: v })} />
          <Select label="stopping rule" value={design} options={DESIGNS} onChange={(v) => set({ design: v })} />
          <NumberField
            label="paths"
            value={drawn}
            onChange={(v) => set({ drawn: v })}
            min={1}
            max={50}
            step={1}
            integer
            format={(v) => String(v)}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />
        </>
      }
      readouts={[
        { label: 'false-positive rate (simulated)', value: formatNumber(final) },
        { label: design === 'naive' ? 'exact' : 'designed', value: formatNumber(exact) },
        { label: 'threshold at first look', value: formatNumber(r.bounds[0]) },
        { label: 'threshold at last look', value: formatNumber(r.bounds[K - 1]) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={360 / 320} build={buildPaths} />
        <ResponsiveChart aspect={360 / 320} build={buildRate} />
      </div>
    </FigureFrame>
  )
}

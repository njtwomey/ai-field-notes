import { useCallback, useMemo, useState } from 'react'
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
import { fitRange } from 'omai-render/figure'
import { entropy } from 'omai-engine/information'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { shapeletDistance, shapeletSplit } from 'omai-engine/timeseries'
import { slotColour, zeroRange } from '../../_shared/figure-helpers'

const PER_CLASS = 8
const LENGTH = 60
const SHOWN = 3

/**
 * Two classes of noisy series. Class 1 contains a sharp spike-and-dip at a random position; class 0 contains a smooth
 * bump instead. The best shapelet is searched among all subsequences of the first two class-1 series.
 */
function dataset(seed: number, noise: number) {
  const g = new Generator(keyFromPath(0, seed))
  const make = (label: number) => {
    const x: number[] = []
    let level = 0
    for (let t = 0; t < LENGTH; t++) {
      level = 0.8 * level + 0.3 * item(g.normal([]))
      x.push(level + noise * item(g.normal([])))
    }
    const at = 5 + Math.floor(item(g.uniform([])) * (LENGTH - 20))
    for (let k = 0; k < 10; k++) {
      x[at + k] +=
        label === 1
          ? k < 4
            ? 1.2 * k
            : k < 7
              ? 3.6 - 2.4 * (k - 3)
              : -3.6 + 1.2 * (k - 6)
          : 1.5 * Math.sin((Math.PI * k) / 9)
    }
    return x
  }
  const series: number[][] = []
  const labels: number[] = []
  for (let c = 0; c < 2; c++) {
    for (let i = 0; i < PER_CLASS; i++) {
      series.push(make(c))
      labels.push(c)
    }
  }
  return { series, labels }
}

/** The z-normalised subsequence distance: root mean squared difference to the best window, and where it is. */
function match(series: number[], shapelet: number[]) {
  const m = shapeletDistance(series, shapelet, true)
  return { distance: Math.sqrt(m.distance), position: m.position }
}

/** Information gain in bits of splitting labelled points at `threshold` (distance < threshold goes left). */
function informationGain(distances: number[], labels: number[], threshold: number): number {
  const counts = (pick: (i: number) => boolean) => [0, 1].map((c) => labels.filter((y, i) => y === c && pick(i)).length)
  const h = (c: number[]) => (c[0] + c[1] === 0 ? 0 : item(entropy(c, { base: 2 })))
  const left = counts((i) => distances[i] < threshold)
  const right = counts((i) => distances[i] >= threshold)
  const n = labels.length
  const nl = left[0] + left[1]
  return h(counts(() => true)) - (nl / n) * h(left) - ((n - nl) / n) * h(right)
}

export function ShapeletSplit() {
  const tk = useTokens()
  const { values, set } = useParams({ length: 12, noise: 0.2, seed: 2 })

  const r = useMemo(() => {
    const { series, labels } = dataset(values.seed, values.noise)
    const m = values.length
    // Exhaustive search over candidates from two class-1 series, as in the original algorithm but on a small pool.
    let best = { gain: -1, threshold: 0, shapelet: [] as number[], source: 0, start: 0, distances: [] as number[] }
    for (const source of [PER_CLASS, PER_CLASS + 1]) {
      for (let start = 0; start + m <= LENGTH; start++) {
        const shapelet = series[source].slice(start, start + m)
        const distances = series.map((s) => match(s, shapelet).distance)
        const split = shapeletSplit(distances, labels)
        if (split.gain > best.gain)
          best = { gain: split.gain, threshold: split.threshold, shapelet, source, start, distances }
      }
    }
    const positions = series.map((s) => match(s, best.shapelet).position)
    return { series, labels, ...best, positions }
  }, [values.length, values.noise, values.seed])

  // A dragged threshold belongs to the data it was dragged on; new data starts at its own best split.
  const key = `${values.length}-${values.noise}-${values.seed}`
  const [dragged, setDragged] = useState<{ key: string; value: number } | null>(null)
  const t = dragged?.key === key ? dragged.value : r.threshold
  const gain = informationGain(r.distances, r.labels, t)
  const correct = r.distances.filter((d, i) => (d < t ? 1 : 0) === r.labels[i]).length

  // Three series of a class, stacked 4 apart, each with its best-matching window highlighted.
  const panel = useCallback(
    (label: number) => {
      const idx = r.labels
        .map((y, i) => (y === label ? i : -1))
        .filter((i) => i >= 0)
        .slice(0, SHOWN)
      return idx.flatMap((i, k) => {
        const offset = 4 * k
        const s = r.series[i]
        const p = r.positions[i]
        const span = Array.from({ length: values.length }, (_, j) => p + j)
        return [
          { name: 'series', x: s.map((_, j) => j), y: s.map((v) => v + offset), colour: tk.muted },
          {
            name: 'best match to the shapelet',
            x: span,
            y: span.map((j) => s[j] + offset),
            colour: slotColour(tk, label === 1 ? 1 : 0),
          },
        ]
      })
    },
    [r, values.length, tk],
  )
  const curves0 = useMemo(() => panel(0), [panel])
  const curves1 = useMemo(() => panel(1), [panel])
  const range0 = useHeldRange(
    fitRange(
      curves0.flatMap((c) => c.y),
      [0, 1],
      0.04,
    ),
  )
  const range1 = useHeldRange(
    fitRange(
      curves1.flatMap((c) => c.y),
      [0, 1],
      0.04,
    ),
  )
  const build0 = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves0)], {
        figure: fig,
        x: { show: false, limits: [0, LENGTH - 1] },
        y: { show: false, limits: range0 },
      }),
    [curves0, range0],
  )
  const build1 = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves1)], {
        figure: fig,
        x: { show: false, limits: [0, LENGTH - 1] },
        y: { show: false, limits: range1 },
      }),
    [curves1, range1],
  )

  const distanceRange = useHeldRange(zeroRange(r.distances))
  const buildOrderline = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            [0, 1].map((c) => ({
              name: `class ${c}`,
              x: r.distances.filter((_, i) => r.labels[i] === c),
              y: r.distances.filter((_, i) => r.labels[i] === c).map(() => c),
              colour: slotColour(tk, c),
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'distance to the shapelet', limits: distanceRange },
          y: { label: 'class', limits: [-0.5, 1.5], ticks: { interval: 1 } },
        },
      ),
    [r, tk, distanceRange],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A shapelet splits two classes"
      controls={
        <>
          <NumberField
            label="shapelet length"
            value={values.length}
            onChange={(v) => set({ length: v })}
            min={6}
            max={24}
            step={2}
            integer
          />
          <NumberField
            label="noise"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.8}
            step={0.05}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'best information gain', value: `${formatNumber(r.gain)} bits` },
        { label: 'gain at this split', value: `${formatNumber(gain)} bits` },
        { label: 'accuracy at this split', value: `${correct}/${r.labels.length}` },
        { label: 'shapelet from', value: `series ${r.source + 1}, t = ${r.start}` },
      ]}
      caption="Class 1 series contain a sharp spike-and-dip, class 0 a smooth bump, each at a random position in noise. The shapelet is the subsequence, searched among two class-1 series, whose distance to every series best separates the classes. Top: three series of each class with their best-matching window highlighted. Bottom: each series placed on the orderline by its distance to the shapelet; the split sends distances below the threshold to class 1. Drag the green split line to see accuracy and information gain change; change the shapelet length or the noise."
    >
      <div className="space-y-4">
        <div className="grid gap-4 md:grid-cols-2">
          <div className="min-w-0 space-y-1">
            <div className="text-center text-xs text-muted-foreground">class 0 (smooth bump)</div>
            <ResponsiveChart aspect={350 / 220} build={build0} />
          </div>
          <div className="min-w-0 space-y-1">
            <div className="text-center text-xs text-muted-foreground">class 1 (spike and dip)</div>
            <ResponsiveChart aspect={350 / 220} build={build1} />
          </div>
        </div>
        <ResponsiveChart
          aspect={720 / 200}
          narrowAspect={2.4}
          build={buildOrderline}
          overlay={
            <DraggableLine
              colour={tk.tab2}
              axis="x"
              value={t}
              min={0}
              label="split"
              onChange={(x) => setDragged({ key, value: Math.max(0, x) })}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

import { useCallback, useEffect, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useColourMode,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { classifierTest, twoDimensionalPair } from '../_shared/twoSample'

const BOX = 4
const G = toFlat(linspace(-BOX, BOX, 41))
const GRID = G.flatMap((y) => G.map((x) => [x, y]))
const STEP = 0.05
const clamp = (v: number) => Math.min(BOX - 0.5, Math.max(-BOX + 0.5, v))
const snap = (v: number) => Number((Math.round(clamp(v) / STEP) * STEP).toFixed(2))

/** The value once it has stopped changing for `ms` milliseconds, so heavy work follows a slider when it is released. */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/**
 * The classifier two-sample test on the two-dimensional problem: k-nearest neighbours learns to tell P's points from
 * Q's on half of each sample, and its accuracy on the other half is tested against the Binomial(n_test, ½) law that
 * chance would give.
 */
export function ClassifierField() {
  const tokens = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({ mx: 0.8, my: 0, rho: 0, k: 15, n: 150, seed: 1 })

  const data = useMemo(
    () => twoDimensionalPair(values.seed, values.n, values.n, [values.mx, values.my], values.rho),
    [values.seed, values.n, values.mx, values.my, values.rho],
  )
  // The classifier is the slow part: refit when a slider is released.
  const latest = useMemo(() => ({ data, k: values.k }), [data, values.k])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const t = useMemo(() => classifierTest(settled.data.x, settled.data.y, settled.k, GRID), [settled])

  // Signed around ½, so the regions that favour each sample take the two ends of the diverging scale.
  const surface = useMemo(() => {
    const field = G.map((_, r) => t.field.slice(r * G.length, (r + 1) * G.length).map((p) => p - 0.5))
    return [
      heatmap(field, {
        x: G,
        y: G,
        ramp: [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
        range: [-0.5, 0.5],
        centre: 0,
        label: 'P(from Q | x) − ½',
        opacity: stale ? 0.3 : 0.6,
      }),
      contours(field, { x: G, y: G, levels: [0], colour: tokens.fg, labels: false }),
    ]
  }, [t, mode, stale, tokens])

  // The null law of the number correct, drawn as a law of the accuracy.
  const nullBars = useMemo(() => {
    const ks = Array.from({ length: t.nTest + 1 }, (_, i) => i)
    return { x: ks.map((i) => i / t.nTest), y: ks.map((i) => t.nullPmf[i]) }
  }, [t])
  const top = Math.max(...nullBars.y)

  const buildField = useCallback(
    (fig: Figure) => {
      const split = (s: number[][], odd: 0 | 1) => s.filter((_, i) => i % 2 === odd)
      const set2 = (s: number[][], name: string, colour: string, size: number) => ({
        name,
        x: s.map((p) => p[0]),
        y: s.map((p) => p[1]),
        colour,
        size,
      })
      return cartesian(
        [
          ...surface,
          points([
            set2(split(data.x, 0), 'P, training', tokens.tab0, 4),
            set2(split(data.y, 0), 'Q, training', tokens.tab1, 4),
            set2(split(data.x, 1), 'P, held out', tokens.tab0, 7),
            set2(split(data.y, 1), 'Q, held out', tokens.tab1, 7),
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: [-BOX, BOX] },
          y: { label: 'x₂', limits: [-BOX, BOX] },
        },
      )
    },
    [surface, data, tokens],
  )
  const buildNull = useCallback(
    (fig: Figure) => {
      const half = 0.4 / t.nTest
      return cartesian(
        [
          histogram(nullBars.x, {
            bins: nullBars.x.flatMap((x) => [x - half, x + half]),
            weights: nullBars.y,
            name: 'null law',
            colour: tokens.tab2,
            opacity: 0.6,
          }),
          lines([
            {
              name: 'accuracy reached',
              x: [t.accuracy, t.accuracy],
              y: [0, 1.1 * top],
              colour: tokens.fg,
              width: 2,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'held-out accuracy', limits: [0.2, 1] },
          y: { label: 'probability under the null', limits: [0, 1.1 * top] },
        },
      )
    },
    [t, nullBars, top, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A classifier as a two-sample test"
      caption="Left: the classifier's probability that a point came from Q, minus ½, learned from the training half of each sample (small marks); the larger marks are the held-out halves it is scored on. Drag the marker to move Q's mean. Right: the law of the held-out accuracy if P and Q were the same, Binomial(n_test, ½) divided by n_test, and the accuracy reached (black line). An accuracy far into the right tail rejects. With equal means and ρ near ±0.9 the classifier must learn a diagonal pattern; few neighbours make it noisy, too many wash the pattern out."
      controls={
        <>
          <NumberField
            label="correlation of Q, ρ"
            value={values.rho}
            onChange={(v) => set({ rho: v })}
            min={-0.95}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="neighbours k"
            value={values.k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={75}
            step={1}
            integer
            ladder={[1, 15, 75]}
          />
          <NumberField
            label="points in each sample"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={400}
            step={1}
            integer
            ladder={[40, 150, 400]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'held-out accuracy', value: formatNumber(t.accuracy) },
        { label: 'held-out points', value: t.nTest },
        { label: 'binomial p-value', value: formatNumber(t.pValue) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildField}
          overlay={
            <DraggablePoints
              points={[[values.mx, values.my]]}
              constrain={inBox([-BOX + 0.5, BOX - 0.5], [-BOX + 0.5, BOX - 0.5])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ mx: snap(p[0]), my: snap(p[1]) })
              }}
              colour={tokens.fg}
              labels={['mean of Q']}
            />
          }
        />
        <ResponsiveChart square build={buildNull} />
      </div>
    </FigureFrame>
  )
}

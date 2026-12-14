import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { CONTESTED, UNASSIGNED, classify, expectedAccuracy, fit, makeData, type Method, type Vec2 } from './reductions'

const LO = -4
const HI = 4
const GRID = toFlat(linspace(LO, HI, 61))
/** The grid cells row by row, bottom row first (heatmap row 0 is at the bottom). */
const CELLS = GRID.flatMap((b) => GRID.map((a): [number, number] => [a, b]))
const PER_CLASS = 40
const CLASS_NAMES = ['class 1', 'class 2', 'class 3', 'class 4']
/** Class 2 sits between classes 1 and 3, so no line separates it from the rest. */
const START: Vec2[] = [
  [-2.3, -1],
  [0, -0.8],
  [2.3, -1],
  [0, 1.9],
]

const METHODS: { value: Method; label: string }[] = [
  { value: 'ovr-argmax', label: 'OvR argmax' },
  { value: 'ovr-claimed', label: 'OvR claims' },
  { value: 'ovo', label: 'OvO vote' },
  { value: 'ecoc', label: 'ECOC Hamming' },
  { value: 'ecoc-loss', label: 'ECOC loss' },
  { value: 'multinomial', label: 'multinomial' },
]

const clamp = (v: number) => Math.min(Math.max(v, LO + 0.3), HI - 0.3)

/** The part of the line w0 + w1 x1 + w2 x2 = 0 inside the plot, as two end points (none if it misses the plot). */
function boundary([w0, w1, w2]: [number, number, number]): { x: number[]; y: number[] } {
  if (Math.abs(w2) >= Math.abs(w1)) {
    if (w2 === 0) return { x: [], y: [] }
    return { x: [LO, HI], y: [LO, HI].map((a) => -(w0 + w1 * a) / w2) }
  }
  return { x: [LO, HI].map((b) => -(w0 + w2 * b) / w1), y: [LO, HI] }
}

/**
 * Four classes on the plane and five ways to classify them with linear logistic classifiers: one-versus-rest (argmax
 * of scores, or only where exactly one classifier claims the point), one-versus-one majority vote, an exhaustive
 * error-correcting output code with Hamming decoding, and multinomial logistic regression.
 */
export function MulticlassReductions({ initial = 'ovr-argmax' }: { initial?: Method }) {
  const t = useTokens()
  const [centres, setCentres] = useState<Vec2[]>(START)
  const { values: state, set } = useParams({ method: initial, spread: 0.8, seed: 3 })
  const { method, spread, seed } = state
  const slots = useMemo(() => [t.tab0, t.tab1, t.tab2, t.tab3], [t])

  const data = useMemo(() => makeData(seed, centres, PER_CLASS, spread), [seed, centres, spread])
  const fitted = useMemo(() => fit(data, method), [data, method])

  const { z, unassigned, contested } = useMemo(() => {
    const flat = classify(fitted, CELLS, data.k).map((d) => d.value)
    const z = GRID.map((_, r) => flat.slice(r * GRID.length, (r + 1) * GRID.length))
    const share = (v: number) => flat.filter((c) => c === v).length / flat.length
    return { z, unassigned: share(UNASSIGNED), contested: share(CONTESTED) }
  }, [fitted, data.k])
  const accuracy = useMemo(() => expectedAccuracy(fitted, data), [fitted, data])

  // The predicted class in its colour; cells with no single class drawn apart: light grey unassigned, dark grey contested.
  const cells = useMemo(
    () => [
      heatmap(
        z.map((r) => r.map((c) => (c < 0 ? Number.NaN : c))),
        { x: GRID, y: GRID, smooth: 'cells', ramp: slots, range: [0, 3], colourBar: false, opacity: 0.45 },
      ),
      heatmap(
        z.map((r) => r.map((c) => (c === UNASSIGNED ? 0 : c === CONTESTED ? 1 : Number.NaN))),
        { x: GRID, y: GRID, smooth: 'cells', ramp: [t.grid, t.muted], range: [0, 1], colourBar: false, opacity: 0.8 },
      ),
    ],
    [z, slots, t],
  )

  const build = useCallback(
    (fig: Figure) => {
      // One-versus-rest draws each binary boundary in its class's colour: the claimed side of line k is class k's.
      const ovr = method === 'ovr-argmax' || method === 'ovr-claimed' ? fitted.weights.map((w) => boundary(w)) : []
      return cartesian(
        [
          ...cells,
          points(
            CLASS_NAMES.map((name, k) => ({
              name,
              x: data.x.filter((_, i) => data.y[i] === k).map((p) => p[0]),
              y: data.x.filter((_, i) => data.y[i] === k).map((p) => p[1]),
              colour: slots[k],
            })),
          ),
          ...(ovr.length > 0
            ? [lines(ovr.map((l, k) => ({ name: `${k + 1} vs rest, score 0`, x: l.x, y: l.y, colour: slots[k] })))]
            : []),
        ],
        { figure: fig, x: { label: 'x₁', limits: [LO, HI] }, y: { label: 'x₂', limits: [LO, HI] } },
      )
    },
    [cells, data, fitted, method, slots],
  )

  const pct = (v: number) => `${formatNumber(100 * v)}%`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Four classes, six multiclass rules"
      caption={
        <>
          Four Gaussian classes of 40 points each; every binary classifier is a ridge-penalised linear logistic
          regression. Cells show the predicted class. Light grey cells get no single class: no one-versus-rest
          classifier claims them, or the one-versus-one votes or the Hamming distances to the codewords tie. Dark grey
          cells are claimed by several one-versus-rest classifiers. The output code is the exhaustive code for four
          classes (7 columns, any two codewords 4 bits apart), decoded by Hamming distance or by the summed logistic
          loss. Under the two one-versus-rest rules the coloured lines are the one-versus-rest boundaries. Class 2 lies
          between classes 1 and 3, so no line separates class 2 from the rest. Training accuracy breaks ties at random.
          Drag a class mean to move its cluster.
        </>
      }
      controls={
        <>
          <Select label="method" value={method} options={METHODS} onChange={(v) => set({ method: v })} />
          <NumberField
            label="class spread (standard deviation)"
            value={spread}
            onChange={(v) => set({ spread: v })}
            min={0.3}
            max={1.6}
            step={0.05}
          />
          <NumberField
            label="data seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'training accuracy', value: pct(accuracy) },
        { label: 'plane unassigned', value: pct(unassigned) },
        { label: 'plane contested', value: pct(contested) },
        {
          label: 'binary problems × examples',
          value: fitted.problems === 0 ? 'one joint fit' : `${fitted.problems} × ${fitted.problemSize}`,
        },
      ]}
    >
      <div
        role="img"
        aria-label="Predicted class over the plane for the chosen multiclass rule, with the training points"
      >
        <ResponsiveChart
          aspect={720 / 440}
          narrowAspect={1}
          build={build}
          overlay={
            <DraggablePoints
              points={centres}
              colour={(i) => slots[i] ?? t.fg}
              labels={centres.map((_, k) => `mean ${k + 1}`)}
              onChange={(pts) => setCentres(pts.map((p): Vec2 => [clamp(p[0]), clamp(p[1])]))}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import {
  OVO_RULES,
  UNASSIGNED,
  classifyOvo,
  coupled,
  dagWinner,
  expectedAccuracy,
  fit,
  makeData,
  pairwiseAt,
  votesOf,
  type OvoRule,
  type Vec2,
  type Weights,
} from '../_shared/reductions'

const LO = -4
const HI = 4
const GRID = toFlat(linspace(LO, HI, 71))
const K = 4
const START: Vec2[] = [
  [-2.3, -1],
  [0, -0.8],
  [2.3, -1],
  [0, 1.9],
]
/** Below class 2, where the classifiers of classes 1, 2 and 3 extrapolate and their answers form a cycle. */
const PROBE: Vec2 = [0.3, -3.4]

const RULES: { value: OvoRule; label: string }[] = [
  { value: 'ovo', label: 'votes (ties shown)' },
  { value: 'ovo-confidence', label: 'votes, ties by summed r' },
  { value: 'ovo-dag', label: 'decision DAG, list 1 2 3 4' },
  { value: 'ovo-coupled', label: 'coupled probabilities' },
]
/** The grid cells row by row, bottom row first (heatmap row 0 is at the bottom). */
const CELLS = GRID.flatMap((b) => GRID.map((a): Vec2 => [a, b]))

const PAIRS: [number, number][] = [
  [0, 1],
  [0, 2],
  [0, 3],
  [1, 2],
  [1, 3],
  [2, 3],
]
const pairName = ([a, b]: [number, number]) => `${a + 1}–${b + 1}`
const PAIR_OPTIONS = [
  { value: 'none', label: 'none' },
  ...PAIRS.map((p) => ({ value: pairName(p), label: `${pairName(p)}` })),
]

const clamp = (v: number) => Math.min(Math.max(v, LO + 0.2), HI - 0.2)

/** The part of the line w0 + w1 x1 + w2 x2 = 0 inside the plot, as two end points. */
function boundary([w0, w1, w2]: Weights): { x: number[]; y: number[] } {
  if (Math.abs(w2) >= Math.abs(w1)) {
    if (w2 === 0) return { x: [], y: [] }
    return { x: [LO, HI], y: [LO, HI].map((a) => -(w0 + w1 * a) / w2) }
  }
  return { x: [LO, HI].map((b) => -(w0 + w2 * b) / w1), y: [LO, HI] }
}

const two = (v: number) => v.toFixed(2)

/**
 * One-versus-one on four Gaussian classes: the six pairwise logistic classifiers (engine `oneVsOne` around a binomial
 * `linearModel`), their boundaries, and the class each combination rule predicts over the plane. A probe point reads
 * out the pairwise probabilities, the votes, the decision DAG's tests and the coupled class probabilities (engine
 * `pairwiseCoupling`).
 */
export function PairwiseVoting() {
  const t = useTokens()
  const [handles, setHandles] = useState<Vec2[]>([...START, PROBE])
  const { values, set } = useParams({
    rule: 'ovo' as OvoRule,
    pair: 'none' as string,
    disagree: false as boolean,
    perClass: 20,
    spread: 1.2,
    seed: 5,
  })
  const { rule, pair, disagree, perClass, spread, seed } = values
  const slots = useMemo(() => [t.tab0, t.tab1, t.tab2, t.tab3], [t])
  const centres = useMemo(() => handles.slice(0, K), [handles])
  const probe = handles[K]

  const data = useMemo(() => makeData(seed, centres, perClass, spread), [seed, centres, perClass, spread])
  const fitted = useMemo(() => fit(data, 'ovo'), [data])

  const decisions = useMemo(() => classifyOvo(fitted, CELLS, K), [fitted])

  const { z, tied, split } = useMemo(() => {
    const own = decisions[rule].map((d) => d.value)
    const differ = CELLS.map((_, i) => OVO_RULES.some((m) => decisions[m][i].value !== decisions.ovo[i].value))
    const rows = (v: (i: number) => number) => GRID.map((_, r) => GRID.map((_, c) => v(r * GRID.length + c)))
    return {
      z: rows((i) => own[i]),
      tied: decisions.ovo.filter((d) => d.value === UNASSIGNED).length / CELLS.length,
      split: { mask: rows((i) => (differ[i] ? 1 : Number.NaN)), share: differ.filter(Boolean).length / CELLS.length },
    }
  }, [decisions, rule])

  const accuracy = useMemo(() => expectedAccuracy({ ...fitted, method: rule }, data), [fitted, rule, data])

  const atProbe = useMemo(() => {
    const r = pairwiseAt(fitted, [probe], K)[0]
    return { r, votes: votesOf(r), p: coupled(r), dag: dagWinner(r, [0, 1, 2, 3]) }
  }, [fitted, probe])

  const build = useCallback(
    (fig: Figure) => {
      const chosen = PAIRS.findIndex((p) => pairName(p) === pair)
      const idx = (a: number, b: number) => fitted.pairs.findIndex(([i, j]) => i === a && j === b)
      const segs = PAIRS.map(([a, b]) => ({
        ab: [a, b] as [number, number],
        line: boundary(fitted.weights[idx(a, b)]),
      }))
      return cartesian(
        [
          heatmap(
            z.map((r) => r.map((c) => (c < 0 ? Number.NaN : c))),
            { x: GRID, y: GRID, smooth: 'cells', ramp: slots, range: [0, 3], colourBar: false, opacity: 0.45 },
          ),
          heatmap(
            z.map((r) => r.map((c) => (c === UNASSIGNED ? 0 : Number.NaN))),
            {
              x: GRID,
              y: GRID,
              smooth: 'cells',
              ramp: [t.grid, t.grid],
              range: [0, 1],
              colourBar: false,
              opacity: 0.9,
            },
          ),
          ...(disagree
            ? [
                heatmap(split.mask, {
                  x: GRID,
                  y: GRID,
                  smooth: 'cells',
                  ramp: [t.muted, t.muted],
                  range: [0, 1],
                  colourBar: false,
                  opacity: 0.85,
                }),
              ]
            : []),
          lines(
            segs.map(({ ab, line }, m) => ({
              name: `${pairName(ab)} boundary`,
              x: line.x,
              y: line.y,
              colour: m === chosen ? t.fg : t.muted,
              width: m === chosen ? 2.5 : 1,
              dash: m === chosen ? ('solid' as const) : ('dashed' as const),
            })),
          ),
          points(
            Array.from({ length: K }, (_, k) => ({
              name: `class ${k + 1}`,
              x: data.x.filter((_, i) => data.y[i] === k).map((p) => p[0]),
              y: data.x.filter((_, i) => data.y[i] === k).map((p) => p[1]),
              colour: slots[k],
              size: chosen >= 0 && !PAIRS[chosen].includes(k) ? 4 : 7,
            })),
          ),
          points([{ name: 'probe', x: [probe[0]], y: [probe[1]], colour: t.fg, symbol: 'diamond', size: 12 }]),
        ],
        { figure: fig, x: { label: 'x₁', limits: [LO, HI] }, y: { label: 'x₂', limits: [LO, HI] } },
      )
    },
    [z, split, disagree, fitted, pair, data, probe, slots, t],
  )

  const pct = (v: number) => `${formatNumber(100 * v)}%`
  const { r, votes, p, dag } = atProbe
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Six pairwise classifiers, four ways to combine them"
      caption={
        <>
          Four Gaussian classes; each of the six pairwise classifiers is a ridge-penalised logistic regression fitted on
          the two classes it separates (dashed lines, score 0). Cells show the class the chosen rule predicts. Light
          grey cells are vote ties: there the pairwise answers form a cycle. The ties sit where classifiers extrapolate
          away from their two classes, often far from all data, and the four rules disagree mostly there (switch on
          &ldquo;show where the rules disagree&rdquo;). Highlighting a pair draws its boundary in ink and shrinks the
          points of the two classes it never saw: its votes there come from an incompetent classifier. Drag a class mean
          to move its cluster, and the diamond to read the pairwise probabilities, votes, decision DAG and coupled
          probabilities at that point.
        </>
      }
      controls={
        <>
          <Select label="rule" value={rule} options={RULES} onChange={(v) => set({ rule: v })} />
          <Select label="highlight pair" value={pair} options={PAIR_OPTIONS} onChange={(v) => set({ pair: v })} />
          <Toggle label="show where the rules disagree" value={disagree} onChange={(v) => set({ disagree: v })} />
          <NumberField
            label="points per class"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={5}
            max={80}
            step={1}
            integer
            ladder={[5, 10, 20, 40, 80]}
          />
          <NumberField
            label="class spread (standard deviation)"
            value={spread}
            onChange={(v) => set({ spread: v })}
            min={0.3}
            max={2}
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
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'training accuracy', value: pct(accuracy) },
        { label: 'plane tied under votes', value: pct(tied) },
        { label: 'plane where rules disagree', value: pct(split.share) },
        {
          label: 'probe r₁₂ r₁₃ r₁₄ r₂₃ r₂₄ r₃₄',
          value: PAIRS.map(([a, b]) => two(r[a][b])).join(' '),
        },
        { label: 'probe votes', value: votes.join(', ') },
        {
          label: 'probe DAG',
          value: `${dag.tests.map(pairName).join(', ')} → ${dag.winner + 1}`,
        },
        { label: 'probe coupled p', value: p.map(two).join(', ') },
      ]}
    >
      <div
        role="img"
        aria-label="Predicted class over the plane for a one-versus-one rule, with the pairwise boundaries"
      >
        <ResponsiveChart
          aspect={720 / 440}
          narrowAspect={1}
          build={build}
          overlay={
            <DraggablePoints
              points={handles}
              colour={(i) => (i < K ? slots[i] : t.fg)}
              labels={[...centres.map((_, k) => `mean ${k + 1}`), 'probe']}
              onChange={(pts) => setHandles(pts.map((q): Vec2 => [clamp(q[0]), clamp(q[1])]))}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

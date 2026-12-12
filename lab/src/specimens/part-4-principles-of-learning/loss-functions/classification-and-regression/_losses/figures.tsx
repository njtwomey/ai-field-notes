/**
 * Loss functions (omai-engine/losses): the margin surrogates of the 0–1 loss and their derivatives by omai's autodiff,
 * the regression losses of the residual, and the ranking losses on a toy list with the push each score gets from one
 * gradient step.
 */
import { useCallback, useMemo, useState } from 'react'
import { grad } from 'omai-engine/autodiff'
import {
  approxNdcg,
  binaryCrossEntropyWithLogits,
  exponential,
  hinge,
  huber,
  lambdaRank,
  listMle,
  listNet,
  logCosh,
  logistic,
  mae,
  modifiedHuber,
  mse,
  pairwiseHinge,
  pinball,
  rankNet,
  softmaxRanking,
  squaredHinge,
} from 'omai-engine/losses'
import { div, item, linspace, sum, tensor, toFlat, zeros, type Value } from 'omai-engine/tensor'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import { extentOf, padRange, type Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'

const fmt = (v: number) => formatNumber(v)

// ---------------------------------------------------------------------------------------------------------------------
// 1. Classification surrogates as functions of the margin.

type SurrogateName = 'zeroOne' | 'hinge' | 'squaredHinge' | 'logistic' | 'exponential' | 'modifiedHuber'

/** φ(m) elementwise in the margin m = y f(x): omai's margin losses at label +1 (the logistic loss in bits). */
const PHI: Record<Exclude<SurrogateName, 'zeroOne'>, (m: Value) => Value> = {
  hinge: (m) => hinge(m, 1, { reduction: 'none' }),
  squaredHinge: (m) => squaredHinge(m, 1, { reduction: 'none' }),
  logistic: (m) => div(logistic(m, 1, { reduction: 'none' }), Math.LN2),
  exponential: (m) => exponential(m, 1, { reduction: 'none' }),
  modifiedHuber: (m) => modifiedHuber(m, 1, { reduction: 'none' }),
}
/** φ and φ′ at margins: the 0–1 loss is the indicator of m ≤ 0, flat on either side of 0. */
function surrogate(key: SurrogateName, m: number[]): { y: number[]; dy: number[] } {
  if (key === 'zeroOne') return { y: m.map((v) => (v <= 0 ? 1 : 0)), dy: m.map(() => 0) }
  const f = PHI[key]
  const x = tensor(m)
  return { y: Array.from(toFlat(f(x))), dy: Array.from(toFlat(grad((v: Value) => sum(f(v)))(x))) }
}

const SURROGATES: { key: SurrogateName; label: string; slot: number }[] = [
  { key: 'zeroOne', label: '0–1', slot: 0 },
  { key: 'hinge', label: 'hinge', slot: 1 },
  { key: 'squaredHinge', label: 'squared hinge', slot: 2 },
  { key: 'logistic', label: 'logistic (bits)', slot: 3 },
  { key: 'exponential', label: 'exponential', slot: 4 },
  { key: 'modifiedHuber', label: 'modified Huber', slot: 5 },
]
const MX = Array.from(toFlat(linspace(-2.5, 2.5, 401)))
const CURVES = SURROGATES.map((s) => ({ ...s, ...surrogate(s.key, MX) }))
const snapM = (v: number) => Math.min(2.5, Math.max(-2.5, Number(v.toFixed(2))))

export function MarginLossesSpecimen() {
  const t = useTokens()
  const shown = useParams<Record<SurrogateName, boolean>>({
    zeroOne: true,
    hinge: true,
    squaredHinge: false,
    logistic: true,
    exponential: true,
    modifiedHuber: false,
  })
  const { values, set } = useParams({ m: -0.5 })
  const m = values.m
  const active = CURVES.filter((c) => shown.values[c.key])
  const atM = useMemo(() => new Map(SURROGATES.map((s) => [s.key, surrogate(s.key, [m])])), [m])
  const handle = (
    <DraggableLine axis="x" value={m} onChange={(v) => set({ m: snapM(v) })} min={-2.5} max={2.5} label="m" />
  )
  const top = useCallback(
    (fig: Figure) =>
      cartesian([lines(active.map((c) => ({ name: c.label, x: MX, y: c.y, colour: slot(t, c.slot) })))], {
        figure: fig,
        x: { label: 'margin m', limits: [-2.5, 2.5] },
        y: { label: 'φ(m)', limits: [0, 4] },
      }),
    [active, t],
  )
  const bottom = useCallback(
    (fig: Figure) =>
      cartesian([lines(active.map((c) => ({ name: c.label, x: MX, y: c.dy, colour: slot(t, c.slot) })))], {
        figure: fig,
        x: { label: 'margin m', limits: [-2.5, 2.5] },
        y: { label: 'φ′(m)', limits: [-3, 0.5] },
        legend: false,
      }),
    [active, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Classification losses as functions of the margin"
      purpose="Every convex surrogate lies above the 0–1 loss and passes through (0, 1); they differ in how hard they push on badly misclassified points (m ≪ 0) and whether they stop pushing once m > 1."
      controls={
        <ControlPanel title="1 · surrogates" columns={3}>
          {SURROGATES.map((s) => (
            <Toggle
              key={s.key}
              label={s.label}
              value={shown.values[s.key]}
              onChange={(v) => shown.set({ [s.key]: v })}
            />
          ))}
        </ControlPanel>
      }
      readouts={[
        { label: 'margin m = y·f(x)', value: fmt(m) },
        ...active.map((c) => {
          const v = atM.get(c.key)
          return { label: `${c.label}: φ, φ′`, value: v ? `${fmt(v.y[0])}, ${fmt(v.dy[0])}` : '—' }
        }),
      ]}
      caption="omai-engine/losses margin losses at label +1, φ(m) above and its derivative from omai's autodiff below (the 0–1 loss is flat on either side of 0). Drag the margin. The exponential loss's slope grows without bound for m < 0, so outliers dominate it; the hinge's slope is −1 there and 0 beyond m = 1; the logistic loss never quite stops pushing."
    >
      <div className="flex w-full flex-col gap-2">
        <ResponsiveChart aspect={720 / 270} narrowAspect={1.3} build={top} overlay={handle} />
        <ResponsiveChart aspect={720 / 180} narrowAspect={2} build={bottom} overlay={handle} />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Regression losses of the residual.

const RESIDUALS = linspace(-4, 4, 401)
const RX = Array.from(toFlat(RESIDUALS))
const ZERO = zeros([401])

export function RegressionLossesSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ delta: 1, tau: 0.8 })
  const { delta, tau } = values
  const series = useMemo(() => {
    const none = { reduction: 'none' as const }
    // Predictions ŷ = r against targets 0, so the residual ŷ − y is r.
    const curves: [string, Value][] = [
      ['squared', mse(RESIDUALS, ZERO, none)],
      ['absolute', mae(RESIDUALS, ZERO, none)],
      [`Huber (δ = ${fmt(delta)})`, huber(RESIDUALS, ZERO, { ...none, delta })],
      ['log-cosh', logCosh(RESIDUALS, ZERO, none)],
      [`pinball (τ = ${fmt(tau)})`, pinball(RESIDUALS, ZERO, { ...none, tau })],
    ]
    return curves.map(([name, y], k) => ({ name, y: Array.from(toFlat(y)), slot: k }))
  }, [delta, tau])
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(series.map((c) => ({ name: c.name, x: RX, y: c.y, colour: slot(t, c.slot) })))], {
        figure: fig,
        x: { label: 'residual ŷ − y', limits: [-4, 4] },
        y: { label: 'loss', limits: [0, 4] },
      }),
    [series, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Regression losses of the residual"
      purpose="Squared loss grows quadratically, so one outlier can dominate it; Huber and log-cosh are quadratic near zero and linear beyond; the pinball loss tilts the absolute loss so that its minimiser is a quantile."
      controls={
        <ControlPanel title="1 · shape parameters" columns={2}>
          <NumberField label="Huber δ" value={delta} onChange={(v) => set({ delta: v })} min={0.1} max={3} step={0.1} />
          <NumberField
            label="pinball τ"
            value={tau}
            onChange={(v) => set({ tau: v })}
            min={0.05}
            max={0.95}
            step={0.05}
          />
        </ControlPanel>
      }
      caption="omai-engine/losses with reduction 'none', as functions of the prediction minus the target. The pinball loss costs τ per unit of under-prediction (left) and 1 − τ per unit of over-prediction (right)."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Ranking losses on a toy list.

const GRADES = [3, 2, 2, 1, 0, 0]
const RELEVANT = GRADES.map((g) => (g > 0 ? 1 : 0))
type RankingId =
  | 'pointwiseBce'
  | 'pointwiseSquaredError'
  | 'rankNet'
  | 'pairwiseHinge'
  | 'lambdaRank'
  | 'listwiseSoftmax'
  | 'listNet'
  | 'listMle'
  | 'approxNdcg'
/** Each loss of one list (summed over its items or pairs where omai would average them). */
const RANKING: { value: RankingId; label: string; f: (s: Value) => Value }[] = [
  {
    value: 'pointwiseBce',
    label: 'pointwise: binary cross-entropy',
    f: (s) => binaryCrossEntropyWithLogits(s, RELEVANT, { reduction: 'sum' }),
  },
  { value: 'pointwiseSquaredError', label: 'pointwise: squared error', f: (s) => mse(s, GRADES, { reduction: 'sum' }) },
  { value: 'rankNet', label: 'pairwise: RankNet', f: (s) => rankNet(s, GRADES, { reduction: 'sum' }) },
  {
    value: 'pairwiseHinge',
    label: 'pairwise: hinge (RankSVM)',
    f: (s) => pairwiseHinge(s, GRADES, { reduction: 'sum' }),
  },
  { value: 'lambdaRank', label: 'pairwise: LambdaRank', f: (s) => lambdaRank(s, GRADES) },
  { value: 'listwiseSoftmax', label: 'listwise: softmax cross-entropy', f: (s) => softmaxRanking(s, GRADES) },
  { value: 'listNet', label: 'listwise: ListNet', f: (s) => listNet(s, GRADES) },
  { value: 'listMle', label: 'listwise: ListMLE', f: (s) => listMle(s, GRADES) },
  { value: 'approxNdcg', label: 'listwise: ApproxNDCG', f: (s) => approxNdcg(s, GRADES) },
]
const OPTIONS = RANKING.map(({ value, label }) => ({ value, label }))
const POSITIONS = GRADES.map((_, i) => i)
const ITEM_NAMES = GRADES.map((g, i) => `${i + 1} (grade ${g})`)
const itemAxis = {
  label: 'item',
  limits: [-0.5, GRADES.length - 0.5] as [number, number],
  ticks: { interval: 1 },
  format: (v: number) => (Number.isInteger(v) ? (ITEM_NAMES[v] ?? '') : ''),
}
const BAR_EDGES = POSITIONS.flatMap((k) => [k - 0.4, k + 0.4])
const SCORE_BOX = POSITIONS.map((i) => chain(alongAxis('y', i), inBox([i, i], [-3, 3])))
const snapScore = (v: number) => Math.min(3, Math.max(-3, Number(v.toFixed(2))))

export function RankingLossesSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ id: 'lambdaRank' as RankingId })
  const [scores, setScores] = useState<number[]>([0.2, 1.1, -0.3, 0.8, 0.5, -0.9])
  const id = values.id
  const loss = RANKING.find((r) => r.value === id) ?? RANKING[0]
  const s = useMemo(() => tensor(scores), [scores])
  const push = useMemo(() => Array.from(toFlat(grad(loss.f)(s)), (g) => -g), [s, loss])
  const lossValues = useMemo(() => RANKING.map((r) => ({ label: r.label, v: item(r.f(s)) })), [s])
  const pushRange = useHeldRange(padRange(extentOf([0, ...push]) ?? [-1, 1], 0.08), id)
  const handles = (
    <DraggablePoints
      points={POSITIONS.map((i): [number, number] => [i, scores[i]])}
      constrainEach={(i) => SCORE_BOX[i]}
      colour={slot(t, 0)}
      labels={POSITIONS.map((i) => `item ${i + 1}`)}
      onChange={(pts) => setScores(pts.map((p) => snapScore(p[1])))}
    />
  )
  const top = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(POSITIONS, {
            bins: BAR_EDGES,
            weights: GRADES,
            name: 'relevance grade',
            colour: t.muted,
            opacity: 0.7,
          }),
          points([{ name: 'score', x: POSITIONS, y: scores, colour: slot(t, 0), size: 9 }]),
        ],
        { figure: fig, x: itemAxis, y: { label: 'score (bars: grade)', limits: [-3, 3.5] } },
      ),
    [scores, t],
  )
  const bottom = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(POSITIONS, {
            bins: BAR_EDGES,
            weights: push,
            name: '−∂loss/∂score',
            colour: slot(t, 1),
            opacity: 1,
          }),
        ],
        { figure: fig, x: itemAxis, y: { label: 'push', limits: pushRange } },
      ),
    [push, pushRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Ranking losses on a toy list"
      purpose="Each ranking loss pushes item scores in the direction that lowers it: pointwise losses toward each item's own target, pairwise losses apart for misordered pairs, listwise losses by the softmax of the whole list; LambdaRank weights each pair by the NDCG it would gain."
      controls={<Select label="loss" value={id} options={OPTIONS} onChange={(v) => set({ id: v })} />}
      readouts={lossValues.map((v) => ({ label: v.label, value: fmt(v.v) }))}
      caption={`Six items with relevance grades ${GRADES.join(', ')} (grey bars). Top: their scores; drag any score up or down. Bottom: minus the gradient of the chosen loss (omai's autodiff through omai-engine/losses), the push each score gets from one gradient step. Pointwise and pairwise losses are summed over the list's items or pairs; omai's softmax cross-entropy weights each item's −log softmax by its grade.`}
    >
      <div className="flex w-full flex-col gap-2">
        <ResponsiveChart aspect={720 / 270} narrowAspect={1.3} build={top} overlay={handles} />
        <ResponsiveChart aspect={720 / 180} narrowAspect={2} build={bottom} />
      </div>
    </FigureFrame>
  )
}

import { useCallback, useMemo } from 'react'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { type ConstraintLoss, descentPath, lossAt, lossGrid } from '../_shared/semantic-loss'

const LOSSES: { value: ConstraintLoss; label: string }[] = [
  { value: 'semantic', label: 'semantic loss' },
  { value: 'cnf', label: 'fuzzy, CNF' },
  { value: 'dnf', label: 'fuzzy, DNF' },
  { value: 'entropy', label: 'entropy' },
]
const AXIS = Array.from({ length: 49 }, (_, i) => 0.01 + (0.98 * i) / 48)
const CAP = 3
const KEEP = inBox([0.02, 0.98], [0.02, 0.98])
const snap = (v: number) => Math.round(v * 100) / 100
const fmt = (v: number) => formatNumber(v, { digits: 3 })

/**
 * Three independent output probabilities under the exactly-one constraint: a loss over (p1, p2) with p3 fixed, and
 * gradient descent on the three logits from a draggable start, for the semantic loss, the product-fuzzy relaxation in
 * two equivalent encodings, and entropy minimisation.
 */
export function SemanticLossSurface() {
  const t = useTokens()
  const { values, set } = useParams({
    loss: 'semantic' as ConstraintLoss,
    p1: 0.4,
    p2: 0.3,
    p3: 0.2,
    rate: 1,
    steps: 100,
  })
  const { loss, p1, p2, p3, rate, steps } = values
  const grid = useMemo(() => lossGrid(loss, p3, AXIS), [loss, p3])
  const capped = useMemo(() => grid.value.map((row) => row.map((v) => Math.min(v, CAP))), [grid])
  const here = useMemo(() => lossAt(loss, [p1, p2, p3]), [loss, p1, p2, p3])
  const path = useMemo(() => descentPath(loss, [p1, p2, p3], rate, steps), [loss, p1, p2, p3, rate, steps])
  const end = path.p[path.p.length - 1] ?? [p1, p2, p3]

  const buildSurface = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(capped, {
            x: AXIS,
            y: AXIS,
            ramp: palette.sequential,
            range: [0, CAP],
            label: `loss at p₃ = ${p3.toFixed(2)} (capped at ${CAP})`,
          }),
          contours(capped, {
            x: AXIS,
            y: AXIS,
            levels: [0.25, 0.5, 1, 1.5, 2, 2.5],
            colour: t.fg,
            width: 0.8,
            opacity: 0.5,
          }),
          lines([
            {
              name: 'descent path',
              x: path.p.map((q) => q[0] ?? 0),
              y: path.p.map((q) => q[1] ?? 0),
              colour: t.fg,
              width: 2.5,
            },
          ]),
          points([{ name: 'end', x: [end[0] ?? 0], y: [end[1] ?? 0], colour: t.fg, symbol: 'diamond', size: 10 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'p₁', limits: [0, 1] },
          y: { label: 'p₂', limits: [0, 1] },
        },
      ),
    [capped, p3, path, end, t],
  )

  const buildPath = useCallback(
    (fig: Figure) => {
      const x = path.p.map((_, i) => i)
      return cartesian(
        [
          lines([
            { name: '$p_1$', x, y: path.p.map((q) => q[0] ?? 0), colour: t.tab0, width: 2 },
            { name: '$p_2$', x, y: path.p.map((q) => q[1] ?? 0), colour: t.tab1, width: 2 },
            { name: '$p_3$', x, y: path.p.map((q) => q[2] ?? 0), colour: t.tab2, width: 2 },
            { name: '$P$(exactly one)', x, y: path.count, colour: t.fg, width: 2, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          title: 'output probabilities during descent on the logits',
          x: { label: 'step', limits: [0, steps] },
          y: { label: 'probability', limits: [0, 1] },
        },
      )
    },
    [path, steps, t],
  )

  const label = LOSSES.find((l) => l.value === loss)?.label ?? loss
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Semantic loss against fuzzy relaxations and entropy"
      caption={`Three sigmoid outputs $p_1, p_2, p_3$ under the constraint that exactly one is true. The semantic loss is $-\\log$ of the probability that independent draws from the outputs satisfy the constraint. The fuzzy losses are $-\\log$ of the constraint's product-t-norm truth value, written in conjunctive normal form (at least one, and no two) or in disjunctive normal form (one of three exclusive cases); the two formulas are equivalent and the losses are not. Entropy is the sum of the three binary entropies, the loss of entropy minimisation. Top: the chosen loss over $p_1$ and $p_2$ with $p_3$ held at its start value, with contours. Drag the circle to move the start $(p_1, p_2)$; the start of $p_3$ is a field. The ink path is gradient descent on the three logits, projected onto $(p_1, p_2)$, and the ink diamond is where it ends. Bottom: the three probabilities along the descent ($p_1$ blue, $p_2$ orange, $p_3$ green), and the probability of satisfying the constraint (ink dashed). The three logical losses end at a one-hot output; entropy makes every output confident, so from most starts it ends at all false or at two true, violating the constraint.`}
      controls={
        <>
          <Choice label="loss" value={loss} options={LOSSES} onChange={(v) => set({ loss: v })} width="auto" />
          <NumberField label="start p₃" value={p3} onChange={(v) => set({ p3: v })} min={0.02} max={0.98} step={0.01} />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.01}
            max={10}
            step={0.01}
            ladder={[0.3, 1, 3]}
          />
          <NumberField
            label="descent steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={1}
            max={1000}
            step={1}
            integer
            ladder={[30, 100, 300]}
          />
        </>
      }
      readouts={[
        { label: 'start (p₁, p₂, p₃)', value: `(${fmt(p1)}, ${fmt(p2)}, ${fmt(p3)})` },
        { label: 'P(exactly one) at the start', value: fmt(here.count) },
        { label: `${label} at the start`, value: fmt(here.loss) },
        { label: 'gradient on (p₁, p₂, p₃)', value: `(${here.gradient.map(fmt).join(', ')})` },
        { label: 'end (p₁, p₂, p₃)', value: `(${end.map(fmt).join(', ')})` },
        { label: 'P(exactly one) at the end', value: fmt(path.count[path.count.length - 1] ?? Number.NaN) },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={buildSurface}
          overlay={
            <DraggablePoints
              points={[[p1, p2]]}
              constrain={KEEP}
              onChange={(pts) => {
                const q = pts[0]
                if (q) set({ p1: snap(q[0]), p2: snap(q[1]) })
              }}
              colour={t.tab3}
              labels={['start (p₁, p₂)']}
            />
          }
        />
      </div>
      <ResponsiveChart aspect={720 / 240} narrowAspect={1.4} build={buildPath} />
    </FigureFrame>
  )
}

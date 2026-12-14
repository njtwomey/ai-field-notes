import { useCallback, useMemo } from 'react'
import { cartesian, contours, heatmap, lines, points, vectorField } from 'omai-render/charts'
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
import type { NormName } from 'omai-engine/logic'
import palette from '@design/palette.json'
import { ascentPath, type Connective, connectiveAt, connectiveGrid } from '../_shared/fuzzy'

const FAMILIES: { value: NormName; label: string }[] = [
  { value: 'product', label: 'product' },
  { value: 'lukasiewicz', label: 'Łukasiewicz' },
  { value: 'goedel', label: 'Gödel' },
]
const CONNECTIVES: { value: Connective; label: string }[] = [
  { value: 'and', label: '$a \\wedge b$' },
  { value: 'or', label: '$a \\vee b$' },
  { value: 'residuum', label: '$a \\to b$ ($R$)' },
  { value: 'implies', label: '$a \\to b$ ($S$)' },
]
/** Fine grid for the heatmap, coarse cell centres for the arrows. */
const FINE = Array.from({ length: 61 }, (_, i) => i / 60)
const ARROWS = 10
const COARSE = Array.from({ length: ARROWS }, (_, i) => (i + 0.5) / ARROWS)
const KEEP = inBox([0.02, 0.98], [0.02, 0.98])
const snap = (v: number) => Math.round(v * 100) / 100
const fmt = (v: number) => formatNumber(v, { digits: 3 })

/**
 * One binary connective of a t-norm family over the unit square of truth values: its value as a heatmap, the direction
 * of its gradient as arrows (dots where the gradient vanishes), and gradient ascent on the inputs' logits from a
 * draggable start, compared across the three basic families.
 */
export function FuzzyConnectives() {
  const t = useTokens()
  const { values, set } = useParams({
    family: 'product' as NormName,
    op: 'and' as Connective,
    a: 0.7,
    b: 0.4,
    rate: 2,
    steps: 60,
  })
  const { family, op, a, b, rate, steps } = values
  const familyColour = useMemo(
    (): Record<string, string> => ({ product: t.tab0, lukasiewicz: t.tab1, goedel: t.tab2 }),
    [t],
  )

  const grid = useMemo(() => connectiveGrid(family, op, FINE), [family, op])
  const coarse = useMemo(() => connectiveGrid(family, op, COARSE), [family, op])
  const here = useMemo(() => connectiveAt(family, op, a, b), [family, op, a, b])
  const paths = useMemo(
    () => FAMILIES.map((f) => ({ ...f, path: ascentPath(f.value, op, [a, b], rate, steps) })),
    [op, a, b, rate, steps],
  )
  const current = paths.find((p) => p.value === family)?.path

  const { arrows, still } = useMemo(() => {
    const h = 0.8 / ARROWS
    const out: { from: [number, number]; to: [number, number]; magnitude: number }[] = []
    const zero = { x: [] as number[], y: [] as number[] }
    COARSE.forEach((bv, r) =>
      COARSE.forEach((av, c) => {
        const ga = coarse.da[r][c]
        const gb = coarse.db[r][c]
        const m = Math.hypot(ga, gb)
        if (!(m > 1e-9)) {
          zero.x.push(av)
          zero.y.push(bv)
          return
        }
        out.push({
          from: [av - (h / 2) * (ga / m), bv - (h / 2) * (gb / m)],
          to: [av + (h / 2) * (ga / m), bv + (h / 2) * (gb / m)],
          magnitude: m,
        })
      }),
    )
    return { arrows: out, still: zero }
  }, [coarse])

  const buildSquare = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(grid.value, {
            x: grid.axis,
            y: grid.axis,
            ramp: palette.sequential,
            range: [0, 1],
            label: 'truth value',
            cellText: (v, _r, _c, x, y) => `a = ${x.toFixed(2)}, b = ${y.toFixed(2)}: ${v.toFixed(3)}`,
          }),
          contours(grid.value, {
            x: grid.axis,
            y: grid.axis,
            levels: [0.2, 0.4, 0.6, 0.8],
            colour: t.fg,
            width: 0.8,
            opacity: 0.5,
          }),
          ...(arrows.length ? [vectorField(arrows, { colour: t.fg, width: 1.2, head: 6 })] : []),
          ...(still.x.length ? [points([{ name: 'no gradient', ...still, colour: t.fg, size: 3, opacity: 0.7 }])] : []),
          lines([{ name: 'ascent path', x: current?.a ?? [], y: current?.b ?? [], colour: t.fg, width: 2.5 }]),
          ...(current
            ? [
                points([
                  {
                    name: 'end',
                    x: [current.a[current.a.length - 1]],
                    y: [current.b[current.b.length - 1]],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 10,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'truth value a', limits: [0, 1] },
          y: { label: 'truth value b', limits: [0, 1] },
        },
      ),
    [grid, arrows, still, current, t],
  )

  const buildTruth = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            paths.map((p) => ({
              name: p.label,
              x: p.path.truth.map((_, i) => i),
              y: p.path.truth,
              colour: familyColour[p.value],
              width: p.value === family ? 3 : 1.5,
            })),
          ),
        ],
        {
          figure: fig,
          title: 'truth value during gradient ascent, every family from the same start',
          x: { label: 'step', limits: [0, steps] },
          y: { label: 'truth value', limits: [0, 1] },
        },
      ),
    [paths, family, steps, familyColour],
  )

  const label = CONNECTIVES.find((c) => c.value === op)?.label ?? op
  const familyLabel = FAMILIES.find((f) => f.value === family)?.label ?? family
  const receiving = (Math.abs(here.da) > 1e-9 ? 1 : 0) + (Math.abs(here.db) > 1e-9 ? 1 : 0)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Truth values and gradients of fuzzy connectives"
      caption={`The ${familyLabel} connective ${label} over the unit square of truth values ($a$ across, $b$ up), as a heatmap with contours at 0.2, 0.4, 0.6 and 0.8. Arrows point along the gradient, the direction in which the truth value rises fastest; dots mark cells where both partial derivatives are zero, so training through this connective there changes nothing. $R$ is the residuated implication of the t-norm and $S$ the material implication $\\neg a \\vee b$. Drag the circle to move the start point. The ink path is gradient ascent from that point, run on the logits of $a$ and $b$ (each truth value the sigmoid of its logit, as for a network's output) with the chosen rate and step count, and the ink diamond is where it ends. Below, the truth value along the same ascent for all three families. Gödel moves only one input at a time; Łukasiewicz conjunction has no gradient wherever $a + b < 1$; the product moves both inputs in proportion to the other's value.`}
      controls={
        <>
          <Choice label="t-norm family" value={family} options={FAMILIES} onChange={(v) => set({ family: v })} />
          <Choice label="connective" value={op} options={CONNECTIVES} onChange={(v) => set({ op: v })} width="auto" />
          <NumberField
            label="learning rate on the logits"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.05}
            max={20}
            step={0.05}
            ladder={[0.5, 1, 2, 5]}
          />
          <NumberField
            label="ascent steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={1}
            max={500}
            step={1}
            integer
            ladder={[20, 60, 200]}
          />
        </>
      }
      readouts={[
        { label: 'start (a, b)', value: `(${fmt(a)}, ${fmt(b)})` },
        { label: `value of ${label}`, value: fmt(here.value) },
        { label: '∂/∂a', value: fmt(here.da) },
        { label: '∂/∂b', value: fmt(here.db) },
        { label: 'inputs receiving gradient', value: String(receiving) },
        { label: 'truth after ascent', value: fmt(current ? current.truth[current.truth.length - 1] : Number.NaN) },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={buildSquare}
          overlay={
            <DraggablePoints
              points={[[a, b]]}
              constrain={KEEP}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ a: snap(p[0]), b: snap(p[1]) })
              }}
              colour={t.tab3}
              labels={['start point (a, b)']}
            />
          }
        />
      </div>
      <ResponsiveChart aspect={720 / 240} narrowAspect={1.4} build={buildTruth} />
    </FigureFrame>
  )
}

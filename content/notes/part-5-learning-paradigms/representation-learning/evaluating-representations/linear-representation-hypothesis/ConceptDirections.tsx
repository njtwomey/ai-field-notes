import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onCircle,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { type Concept, direction, inverseCovarianceCosine, logit, plantConcepts } from '../_shared/concepts'

/** Half the side of the plotted square and the radius of the direction handles. */
const R = 3.5
const HANDLE = 3
const KEEP_QUERY = inBox([-R, R], [-R, R])
const ON_CIRCLE = onCircle([0, 0], HANDLE)
const snap = (v: number) => Math.round(v * 20) / 20
const sigmoid = (z: number) => 1 / (1 + Math.exp(-z))

type Steer = 'means' | 'normal'
const CONCEPTS: { value: Concept; label: string }[] = [
  { value: 'c1', label: '$c_1$' },
  { value: 'c2', label: '$c_2$' },
  { value: 'xor', label: '$c_1$ xor $c_2$' },
]
const STEERS: { value: Steer; label: string }[] = [
  { value: 'means', label: 'difference of means' },
  { value: 'normal', label: 'probe normal' },
]

/**
 * Two binary concepts planted along directions u1 and u2 of a two-dimensional activation space, with correlated noise.
 * The chart shows the activations coloured by one concept and that concept's probe boundary, the difference of means
 * and the probe normal of c1, and a query point steered along one of them.
 */
export function ConceptDirections() {
  const t = useTokens()
  const { values, set } = useParams({
    theta1: 0,
    theta2: 90,
    separation: 2,
    noise: 0.5,
    correlation: 0.6,
    seed: 1,
    shown: 'c1' as Concept,
    steer: 'means' as Steer,
    alpha: 1,
    qx: -1,
    qy: -1,
  })
  const { theta1, theta2, separation, noise, correlation, seed, shown, steer, alpha, qx, qy } = values
  const planted = useMemo(
    () => plantConcepts({ theta1, theta2, separation, noise, correlation, seed }),
    [theta1, theta2, separation, noise, correlation, seed],
  )
  const c1 = planted.readings.c1
  const c2 = planted.readings.c2
  const reading = planted.readings[shown]
  const delta = c1.meanDifference
  const deltaLength = Math.hypot(delta[0], delta[1])
  // c1's probe normal, scaled to the length of the difference of means so the two steering vectors compare.
  const normal = useMemo((): [number, number] => {
    const length = Math.hypot(c1.weights[0], c1.weights[1]) || 1
    return [(c1.weights[0] * deltaLength) / length, (c1.weights[1] * deltaLength) / length]
  }, [c1, deltaLength])
  const { q, moved } = useMemo(() => {
    const v = steer === 'means' ? delta : normal
    return { q: [qx, qy] as [number, number], moved: [qx + alpha * v[0], qy + alpha * v[1]] as [number, number] }
  }, [alpha, delta, normal, qx, qy, steer])
  const u1 = useMemo(() => direction(theta1), [theta1])
  const u2 = useMemo(() => direction(theta2), [theta2])

  const build = useCallback(
    (fig: Figure) => {
      const groups = [0, 1].map((value) => {
        const index = reading.labels.map((l, i) => (l === value ? i : -1)).filter((i) => i >= 0)
        return {
          name: `${CONCEPTS.find((c) => c.value === shown)?.label} = ${value}`,
          x: index.map((i) => planted.x[i]),
          y: index.map((i) => planted.y[i]),
          colour: value === 1 ? t.tab1 : t.tab0,
          size: 5,
          opacity: 0.6,
        }
      })
      // The probe boundary w·x + b = 0, drawn across the square along whichever axis it is less steep against.
      const [w0, w1] = reading.weights
      const span = [-R, R]
      const flat = Math.hypot(w0, w1) < 1e-9
      const boundary = flat
        ? { x: [], y: [] }
        : Math.abs(w1) >= Math.abs(w0)
          ? { x: span, y: span.map((x) => -(w0 * x + reading.bias) / w1) }
          : { x: span.map((y) => -(w1 * y + reading.bias) / w0), y: span }
      const steering =
        alpha === 0
          ? []
          : [
              vectorField([{ from: q, to: moved, magnitude: 1 }], {
                colour: steer === 'means' ? t.tab2 : t.tab3,
                width: 2,
                head: 8,
              }),
            ]
      return cartesian(
        [
          points(groups.filter((g) => g.x.length > 0)),
          lines([{ name: 'probe boundary', ...boundary, colour: t.fg, dash: 'dashed' }]),
          vectorField(
            [
              { from: [0, 0], to: [HANDLE * u1[0], HANDLE * u1[1]], magnitude: 1 },
              { from: [0, 0], to: [HANDLE * u2[0], HANDLE * u2[1]], magnitude: 1 },
            ],
            { colour: t.muted, width: 1.5, head: 7 },
          ),
          vectorField([{ from: [0, 0], to: delta, magnitude: 1 }], { colour: t.tab2, width: 2.5, head: 9 }),
          vectorField([{ from: [0, 0], to: normal, magnitude: 1 }], { colour: t.tab3, width: 2.5, head: 9 }),
          ...steering,
          points([
            {
              x: [HANDLE * u1[0], HANDLE * u2[0]],
              y: [HANDLE * u1[1], HANDLE * u2[1]],
              labels: ['$u_1$', '$u_2$'],
              labelOffset: [6, -12],
              symbol: 'none',
            },
            { name: 'steered query', x: [moved[0]], y: [moved[1]], colour: t.fg, symbol: 'diamond', size: 10 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'activation 1', limits: [-R, R] },
          y: { label: 'activation 2', limits: [-R, R] },
        },
      )
    },
    [alpha, delta, moved, normal, planted, q, reading, shown, steer, t, u1, u2],
  )

  const angle =
    (Math.acos(
      Math.max(-1, Math.min(1, (delta[0] * normal[0] + delta[1] * normal[1]) / (deltaLength * deltaLength || 1))),
    ) *
      180) /
    Math.PI
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Concept directions, probes and steering"
      caption="Two binary concepts $c_1$ and $c_2$ are planted in 240 two-dimensional activations: each moves a point by $\pm$ half the separation along its unit direction $u_1$ or $u_2$ (grey arrows), and Gaussian noise with the chosen correlation is added. The points are coloured by the chosen concept and the dashed line is its probe, a linear discriminant. The green arrow is the difference between the mean activations with $c_1 = 1$ and with $c_1 = 0$; the amber arrow is the normal of $c_1$'s probe, scaled to the same length. Drag $u_1$ and $u_2$ by their tips and drag the query point: it is moved by $\alpha$ times the chosen steering vector to the diamond. With correlated noise the probe normal tilts away from the difference of means. Steering along the difference of means leaves $c_2$'s probe unchanged only when $u_1$ and $u_2$ are orthogonal in the inner product of the inverse noise covariance; at a correlation of 0.6 with $u_1$ horizontal that means $u_2$ at about 59°, not 90°. The exclusive-or of the two concepts is present in the activations but no line separates it, and its probe stays near chance."
      controls={
        <>
          <Choice label="colour and probe" value={shown} options={CONCEPTS} onChange={(s) => set({ shown: s })} />
          <Choice label="steer along" value={steer} options={STEERS} onChange={(s) => set({ steer: s })} width="auto" />
          <NumberField
            label="steering scale $\alpha$"
            value={alpha}
            onChange={(a) => set({ alpha: a })}
            min={-3}
            max={3}
            step={0.1}
          />
          <NumberField
            label="noise correlation"
            value={correlation}
            onChange={(c) => set({ correlation: c })}
            min={-0.9}
            max={0.9}
            step={0.05}
          />
          <NumberField
            label="noise standard deviation"
            value={noise}
            onChange={(n) => set({ noise: n })}
            min={0.1}
            max={1.5}
            step={0.05}
          />
          <NumberField
            label="concept separation"
            value={separation}
            onChange={(s) => set({ separation: s })}
            min={0.5}
            max={4}
            step={0.1}
          />
          <NumberField label="seed" value={seed} onChange={(s) => set({ seed: s })} min={1} max={999} integer />
        </>
      }
      readouts={[
        {
          label: `probe accuracy, ${CONCEPTS.find((c) => c.value === shown)?.label}`,
          value: formatNumber(reading.accuracy),
        },
        { label: 'angle between mean difference and probe normal', value: `${formatNumber(angle)}°` },
        {
          label: '$p(c_1 = 1)$: query → steered',
          value: `${formatNumber(sigmoid(logit(c1, q)))} → ${formatNumber(sigmoid(logit(c1, moved)))}`,
        },
        { label: "change in $c_2$'s probe logit", value: formatNumber(logit(c2, moved) - logit(c2, q)) },
        { label: '$\\cos(u_1, u_2)$', value: formatNumber(u1[0] * u2[0] + u1[1] * u2[1]) },
        {
          label: '$\\cos(u_1, u_2)$ under the inverse noise covariance',
          value: formatNumber(inverseCovarianceCosine(u1, u2, correlation)),
        },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[
                [HANDLE * u1[0], HANDLE * u1[1]],
                [HANDLE * u2[0], HANDLE * u2[1]],
                [qx, qy],
              ]}
              constrainEach={(i) => (i < 2 ? ON_CIRCLE : KEEP_QUERY)}
              onChange={(pts) => {
                const [a, b, p] = pts
                const degrees = (pt: readonly number[]) => Math.round((Math.atan2(pt[1], pt[0]) * 180) / Math.PI)
                set({
                  theta1: a ? degrees(a) : theta1,
                  theta2: b ? degrees(b) : theta2,
                  qx: p ? snap(p[0]) : qx,
                  qy: p ? snap(p[1]) : qy,
                })
              }}
              colour={t.tab4}
              labels={['tip of u₁', 'tip of u₂', 'query point']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

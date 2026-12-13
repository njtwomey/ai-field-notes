import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { item, norm } from 'omai-engine/tensor'
import { Button } from '@/components/ui/button'
import { capsulePredictions, dynamicRoutingTrace } from '../_shared/capsule-routing'

const DEG = Math.PI / 180
/** Gain of every part-to-object transformation: a part of length 0.9 predicts an object of length 1.44. */
const GAIN = 1.6
/** The orientation each part has in object A, and in object B (the same four part types, arranged differently). */
const ALPHA = [0, 90, 180, 270].map((d) => d * DEG)
const BETA = [0, 210, 60, 330].map((d) => d * DEG)
const PART_LENGTH = 0.9
const VIEW = 20 * DEG

const rotation = (a: number, gain = 1): number[][] => [
  [gain * Math.cos(a), -gain * Math.sin(a)],
  [gain * Math.sin(a), gain * Math.cos(a)],
]
/** W[i][j]: part i's pose rotated back from its orientation in object j, so a matching part predicts the object's pose. */
const WEIGHTS = ALPHA.map((a, i) => [rotation(-a, GAIN), rotation(-(BETA[i] ?? 0), GAIN)])

const circle = (r: number) => {
  const t = Array.from({ length: 97 }, (_, k) => (2 * Math.PI * k) / 96)
  return { x: t.map((a) => r * Math.cos(a)), y: t.map((a) => r * Math.sin(a)) }
}
const UNIT = circle(1)

/** Part poses arranged as an object with orientations `angles`, viewed at angle `view`. */
const arrangement = (angles: number[], view: number) =>
  angles.map((a) => [PART_LENGTH * Math.cos(a + view), PART_LENGTH * Math.sin(a + view)])

const round2 = (v: number) => Math.round(v * 100) / 100
/** A capsule's length is a probability: cap a dragged pose below 1. */
const capped = (u: readonly number[]): [number, number] => {
  const [x = 0, y = 0] = u
  const n = Math.hypot(x, y)
  return n > 0.99 ? [(0.99 * x) / n, (0.99 * y) / n] : [x, y]
}
const START = arrangement(ALPHA, VIEW).map((u) => capped(u.map(round2)))
const OBJECTS = ['A', 'B'] as const

/** Four part capsules route their predictions to two object capsules by agreement. */
export function RoutingByAgreement() {
  const t = useTokens()
  const [iterations, setIterations] = useState(3)
  const [poses, setPoses] = useState<[number, number][]>(START)
  const playback = usePlayback(iterations, { fps: 60 })
  const step = playback.frame

  const routed = useMemo(() => {
    const predictions = capsulePredictions(WEIGHTS, poses)
    return { predictions, trace: dynamicRoutingTrace(predictions, iterations) }
  }, [poses, iterations])
  const it = routed.trace[step] ?? routed.trace[0]

  const place = (next: readonly (readonly number[])[]) => setPoses(next.map((u) => capped(u.map(round2))))

  const ring = useMemo(() => lines([{ name: 'length 1', ...UNIT, colour: t.muted, dash: 'dashed', width: 1 }]), [t])
  const buildParts = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ring,
          vectorField(
            poses.map((u) => ({ from: [0, 0] as [number, number], to: u, magnitude: 1 })),
            { colour: t.tab0, head: 7, width: 2 },
          ),
        ],
        {
          figure: fig,
          title: 'part capsules $u_i$',
          aspect: 'equal',
          x: { label: 'pose, axis 1', limits: [-1.1, 1.1] },
          y: { label: 'pose, axis 2', limits: [-1.1, 1.1] },
          legend: false,
        },
      ),
    [poses, ring, t],
  )
  const builders = useMemo(
    () =>
      OBJECTS.map((name, j) => (fig: Figure) => {
        if (it === undefined) return cartesian([ring], { figure: fig })
        const preds = routed.predictions.map((row) => row[j] ?? [0, 0])
        const output = it.outputs[j] ?? [0, 0]
        const tip = (v: readonly number[]): [number, number] => [v[0] ?? 0, v[1] ?? 0]
        return cartesian(
          [
            ring,
            ...preds.map((p, i) => {
              const c = it.couplings[i]?.[j] ?? 0
              return vectorField([{ from: [0, 0], to: tip(p), magnitude: 1 }], {
                colour: c < 0.3 ? t.muted : t.fg,
                head: 7,
                width: 1 + 5 * c,
              })
            }),
            vectorField([{ from: [0, 0], to: tip(output), magnitude: 1 }], {
              colour: j === 0 ? t.tab0 : t.tab1,
              head: 9,
              width: 4,
            }),
            points([
              {
                name: 'labels',
                x: [...preds.map((p) => p[0] ?? 0), output[0] ?? 0],
                y: [...preds.map((p) => p[1] ?? 0), output[1] ?? 0],
                labels: [...preds.map((_, i) => `${i + 1}`), `$v_${name}$`],
                symbol: 'none',
                colour: t.fg,
              },
            ]),
          ],
          {
            figure: fig,
            title: `predictions of object ${name}`,
            aspect: 'equal',
            x: { label: 'axis 1', limits: [-1.8, 1.8] },
            y: { label: 'axis 2', limits: [-1.8, 1.8] },
            legend: false,
          },
        )
      }),
    [routed, it, ring, t],
  )
  if (it === undefined) return null
  const couplingsTo = (j: number) => it.couplings.map((c) => formatNumber(c[j] ?? 0)).join(', ')
  const presence = (j: number) => formatNumber(item(norm(it.outputs[j] ?? [0, 0])))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Routing by agreement"
      playback={playback}
      controls={
        <>
          <div className="w-full">
            <Player controller={playback} stamp={(k) => `iteration ${k + 1} of ${iterations}`} />
          </div>
          <NumberField
            label="routing iterations $r$"
            value={iterations}
            onChange={setIterations}
            min={1}
            max={10}
            integer
            ladder={[1, 2, 3, 5, 10]}
          />
          <Button variant="outline" size="sm" onClick={() => place(arrangement(ALPHA, VIEW))}>
            parts as object A
          </Button>
          <Button variant="outline" size="sm" onClick={() => place(arrangement(BETA, VIEW))}>
            parts as object B
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={() =>
              place(poses.map((u) => rotation(30 * DEG).map((r) => (r[0] ?? 0) * u[0] + (r[1] ?? 0) * u[1])))
            }
          >
            turn all parts 30°
          </Button>
        </>
      }
      caption="Left: the outputs of four part capsules, as two-dimensional pose vectors whose length is the probability that the part is present; drag their tips. Middle and right: each part's prediction of the pose of object A and of object B, made by a fixed transformation per part and object, and the object capsule's output $v$ (coloured) at this routing iteration. A prediction's thickness is its coupling coefficient; faint predictions have coupling below 0.3. Step through the iterations: the parts start by sending half of their output to each object, then move it towards the object whose output agrees with their prediction. With the parts arranged as object A, A's predictions coincide, its output grows towards length 1, and B's output shrinks towards 0. Turning all parts together turns $v_A$ by the same angle and leaves its length and the couplings unchanged. Turn one part half a turn: its vote moves to object B, and that single long prediction keeps $v_B$ near length 0.7, because routing has no rule that an object needs several agreeing parts."
      readouts={[
        { label: '$|v_A|$, presence of object A', value: presence(0) },
        { label: '$|v_B|$, presence of object B', value: presence(1) },
        { label: 'couplings of parts 1-4 to A', value: couplingsTo(0) },
        { label: 'couplings of parts 1-4 to B', value: couplingsTo(1) },
      ]}
    >
      <div className="grid gap-3 md:grid-cols-3">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildParts}
          overlay={
            <DraggablePoints
              points={poses}
              labels={poses.map((_, i) => `part ${i + 1}`)}
              colour={t.tab0}
              onChange={(pts) => place(pts)}
            />
          }
        />
        {builders.map((build, j) => (
          <ResponsiveChart key={OBJECTS[j]} className="min-w-0" square build={build} />
        ))}
      </div>
    </FigureFrame>
  )
}

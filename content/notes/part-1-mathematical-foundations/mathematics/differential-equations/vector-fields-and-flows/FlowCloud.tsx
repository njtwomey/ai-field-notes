import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { polygonArea } from 'omai-engine/numerics/geometry'
import { directionField, integrate } from '../_shared/ode'

type Field = 'rotation' | 'saddle' | 'sink' | 'pendulum' | 'damped'
const FIELDS: Record<Field, { label: string; f: (x: number, y: number) => [number, number]; div: number }> = {
  rotation: { label: 'rotation', f: (x, y) => [-y, x], div: 0 },
  saddle: { label: 'saddle', f: (x, y) => [0.5 * x, -0.5 * y], div: 0 },
  sink: { label: 'sink', f: (x, y) => [-0.4 * x, -0.4 * y], div: -0.8 },
  pendulum: { label: 'pendulum', f: (x, y) => [y, -Math.sin(x)], div: 0 },
  damped: { label: 'damped pendulum', f: (x, y) => [y, -Math.sin(x) - 0.5 * y], div: -0.5 },
}
const R = 3.5
const RANGE: [number, number] = [-R, R]
const SIDE = 0.8
const H = 0.02
// The player runs t from 0 to T_END; each frame is STRIDE solver steps.
const T_END = 6
const STRIDE = 2
const FRAMES = Math.round(T_END / H / STRIDE) + 1
const timeAt = (f: number) => f * STRIDE * H

/** The boundary of a square patch (walked anticlockwise) and a grid of points inside it. */
function patch([cx, cy]: [number, number]) {
  const boundary: [number, number][] = []
  const n = 20
  const s = SIDE / 2
  const corners: [number, number][] = [
    [-s, -s],
    [s, -s],
    [s, s],
    [-s, s],
  ]
  for (let k = 0; k < 4; k++) {
    const [ax, ay] = corners[k]
    const [bx, by] = corners[(k + 1) % 4]
    for (let i = 0; i < n; i++) boundary.push([cx + ax + ((bx - ax) * i) / n, cy + ay + ((by - ay) * i) / n])
  }
  const inside: [number, number][] = []
  for (let i = 0; i < 6; i++)
    for (let j = 0; j < 6; j++) inside.push([cx - s + (SIDE * (i + 0.5)) / 6, cy - s + (SIDE * (j + 0.5)) / 6])
  return { boundary, inside }
}

const CLOUD: [number, number][] = (() => {
  const rs = new Generator(7)
  const normal = () => item(rs.normal([]))
  return Array.from({ length: 250 }, () => [1.1 * normal(), 1.1 * normal()] as [number, number])
})()

/**
 * Carry every point along the flow to T_END with RK4 steps of H (omai-engine's solver on all points at once). Returns
 * the positions at each frame (every STRIDE steps): trajectory[k][i] is point i at time timeAt(k).
 */
function flow(f: (x: number, y: number) => [number, number], pts: [number, number][]) {
  const steps = (FRAMES - 1) * STRIDE
  const g = (_t: number, z: number[]) => z.flatMap((_, i) => (i % 2 === 0 ? f(z[i], z[i + 1]) : []))
  const { xs } = integrate(g, pts.flat(), 0, steps * H, steps, Infinity)
  return xs.filter((_, k) => k % STRIDE === 0).map((z) => pts.map((_, i): [number, number] => [z[2 * i], z[2 * i + 1]]))
}

export function FlowCloud() {
  const tk = useTokens()
  const { values, set } = useParams({ field: 'pendulum' as Field })
  const [centre, setCentre] = useState<[number, number]>([1, 0.5])
  const { f, div } = FIELDS[values.field]

  const arrows = useMemo(() => directionField(f, RANGE, RANGE, 13, 13), [f])
  // The whole flow to T_END, solved once per field (the cloud) and once per field and start (the patch and its centre).
  const cloudFlow = useMemo(() => flow(f, CLOUD), [f])
  const patchFlow = useMemo(() => {
    const p = patch(centre)
    return { nb: p.boundary.length, frames: flow(f, [...p.boundary, ...p.inside, centre]) }
  }, [f, centre])
  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  // A new field opens at t = 0; dragging the patch keeps the time.
  useEffect(() => {
    pause()
    seek(0)
  }, [f, pause, seek])
  const frame = Math.min(playback.frame, patchFlow.frames.length - 1, cloudFlow.length - 1)
  const time = timeAt(frame)

  const moved = useMemo(() => {
    const now = patchFlow.frames[frame]
    const nb = patchFlow.nb
    const boundary = now.slice(0, nb)
    const path: [number, number][] = patchFlow.frames.slice(0, frame + 1).map((z) => z[z.length - 1])
    return {
      boundary,
      inside: now.slice(nb, now.length - 1),
      cloud: cloudFlow[frame],
      path,
      area: Math.abs(item(polygonArea(boundary))),
    }
  }, [patchFlow, cloudFlow, frame])

  const build = useCallback(
    (fig: Figure) => {
      const ring = [...moved.boundary, moved.boundary[0]]
      return cartesian(
        [
          points([
            { name: 'cloud', x: moved.cloud.map((p) => p[0]), y: moved.cloud.map((p) => p[1]), colour: tk.muted },
          ]),
          lines([{ name: 'patch boundary', x: ring.map((p) => p[0]), y: ring.map((p) => p[1]), colour: tk.tab0 }]),
          points([
            {
              name: 'patch points',
              x: moved.inside.map((p) => p[0]),
              y: moved.inside.map((p) => p[1]),
              colour: tk.tab0,
            },
          ]),
          lines([
            {
              name: 'path of the centre',
              x: moved.path.map((p) => p[0]),
              y: moved.path.map((p) => p[1]),
              colour: tk.tab1,
            },
          ]),
          points([{ name: 'start', x: [centre[0]], y: [centre[1]], colour: tk.fg }]),
          vectorField(arrows, { colour: tk.muted, head: 5, width: 1 }),
        ],
        { figure: fig, x: { label: '$x_1$', limits: RANGE }, y: { label: '$x_2$', limits: RANGE }, aspect: 'equal' },
      )
    },
    [moved, centre, arrows, tk],
  )
  const predicted = SIDE * SIDE * Math.exp(div * time)

  return (
    <FigureFrame
      title="A flow moves every point at once"
      width="fill"
      height="auto"
      playback={playback}
      controls={
        <>
          <Select
            label="vector field"
            value={values.field}
            options={(Object.keys(FIELDS) as Field[]).map((k) => ({ value: k, label: FIELDS[k].label }))}
            onChange={(v) => set({ field: v })}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(k) => `$t$ = ${formatNumber(timeAt(k))}`} />
          </div>
        </>
      }
      readouts={[
        { label: '$\\operatorname{div} f$', value: formatNumber(div) },
        { label: 'patch area', value: formatNumber(moved.area) },
        { label: '$0.64 \\cdot \\exp(t \\cdot \\operatorname{div} f)$', value: formatNumber(predicted) },
      ]}
      caption="A square patch of points and a Gaussian cloud (grey) are carried by the flow $\phi_t$ of the chosen vector field. Play to run $t$ from 0 to 6 and watch the patch stretch, shear and turn while the centre traces its path. Drag the ink point to move where the patch starts. The patch area always equals its starting area times $\exp(t \cdot \operatorname{div} f)$: it is preserved where the divergence is 0 and shrinks where it is negative."
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[centre]}
              onChange={(next) => {
                const p = next[0]
                if (p !== undefined) setCentre([p[0], p[1]])
              }}
              constrain={inBox([-3, 3], [-3, 3])}
              colour="var(--wb-fg, #0a0a0a)"
              labels={['patch']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  DraggablePoints,
  FigureFrame,
  Player,
  ResponsiveChart,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { meshHeatRollout } from '../_shared/mesh-heat'

/** Diffusivity of u_t = D u_xx on [0, 1] with u = 0 at both ends, and the time shown at the last frame. */
const D = 0.1
const TIME = 0.5
const FRAMES = 51
/** Where the mesh is drawn, below the curves. */
const MESH_Y = -1.15
const START = [0, 0.06, 0.13, 0.2, 0.34, 0.39, 0.52, 0.63, 0.7, 0.82, 0.92, 1]
const GAP = 0.015
const u0 = (x: number) => Math.sin(Math.PI * x) + 0.5 * Math.sin(3 * Math.PI * x)
const exact = (x: number, t: number) =>
  Math.exp(-(Math.PI ** 2) * D * t) * Math.sin(Math.PI * x) +
  0.5 * Math.exp(-9 * Math.PI ** 2 * D * t) * Math.sin(3 * Math.PI * x)
const fine = Array.from({ length: 201 }, (_, i) => i / 200)

/**
 * The heat equation on an irregular mesh as message passing: messages weighted by the edge lengths against messages
 * that ignore them.
 */
export function MeshHeatMessages() {
  const [mesh, setMesh] = useState(START)
  const playback = usePlayback(FRAMES, { fps: 60 })
  const frame = playback.frame
  const tk = useTokens()

  const runs = useMemo(() => {
    const values = mesh.map(u0)
    return {
      geometric: meshHeatRollout(mesh, values, { diffusivity: D, time: TIME, frames: FRAMES, weights: 'geometric' }),
      uniform: meshHeatRollout(mesh, values, { diffusivity: D, time: TIME, frames: FRAMES, weights: 'uniform' }),
    }
  }, [mesh])

  const t = runs.geometric.times[frame]
  const truth = mesh.map((x) => exact(x, t))
  const worst = (u: number[]) => Math.max(...u.map((v, i) => Math.abs(v - truth[i])))
  const interior = useMemo(() => mesh.slice(1, -1).map((x): [number, number] => [x, MESH_Y]), [mesh])

  const move = (i: number, x: number) =>
    setMesh((m) => {
      const next = m.slice()
      next[i] = Math.min(m[i + 1] - GAP, Math.max(m[i - 1] + GAP, x))
      return next
    })

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'exact solution',
              x: fine,
              y: fine.map((x) => exact(x, t)),
              colour: tk.fg,
              dash: 'dashed',
              width: 2.5,
            },
            { name: 'geometric weights', x: mesh, y: runs.geometric.states[frame], colour: tk.tab0, markers: true },
            { name: 'uniform weights', x: mesh, y: runs.uniform.states[frame], colour: tk.tab1, markers: true },
            { name: 'mesh edges', x: mesh, y: mesh.map(() => MESH_Y), colour: tk.muted },
          ]),
          points([{ name: 'mesh nodes', x: mesh, y: mesh.map(() => MESH_Y), colour: tk.muted, size: 6 }]),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$u(x, t)$', limits: [-1.3, 1.5] } },
      ),
    [mesh, runs, frame, t, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Messages that know the edge lengths"
      playback={playback}
      caption={`The heat equation $u_t = ${D} u_{xx}$ on $[0, 1]$ with both ends held at 0, from $u(x, 0) = \\sin \\pi x + \\tfrac{1}{2} \\sin 3\\pi x$, on a mesh of ${START.length} nodes (the dots on the bottom line). Each interior node $i$ adds $\\Delta t\\, D \\sum_j w_{ij} (u_j - u_i)$ over its two neighbours at every step. Geometric weights $w_{ij} = 2 / (h_{ij} (h_- + h_+))$ use the lengths $h$ of the node's two edges; uniform weights $1/\\bar{h}^2$ use the mean edge length for every edge, as a message function blind to relative positions would. The dashed curve is the exact solution. Drag the mesh nodes to move them; the player steps through time.`}
      controls={
        <div className="w-full">
          <Player controller={playback} stamp={(f) => `$t$ = ${runs.geometric.times[f].toFixed(2)}`} />
        </div>
      }
      readouts={[
        { label: 'time $t$', value: t.toFixed(2) },
        {
          label: 'largest error at the nodes, geometric weights',
          value: worst(runs.geometric.states[frame]).toFixed(3),
        },
        { label: 'largest error at the nodes, uniform weights', value: worst(runs.uniform.states[frame]).toFixed(3) },
        { label: 'explicit steps', value: String(runs.geometric.steps) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={350 / 280}
        build={build}
        overlay={
          <DraggablePoints
            points={interior}
            constrain={alongAxis('x', MESH_Y)}
            colour={tk.tab2}
            labels={interior.map((_, k) => `node ${k + 1}`)}
            onChange={(pts) => {
              const k = pts.findIndex((p, j) => p !== interior[j])
              const p = pts[k]
              if (p) move(k + 1, p[0])
            }}
          />
        }
      />
    </FigureFrame>
  )
}

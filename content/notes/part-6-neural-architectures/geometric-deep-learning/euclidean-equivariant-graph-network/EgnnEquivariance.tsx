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
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  coordinateMpnn,
  egnnNetwork,
  equivarianceCheck,
  type Motion,
  particleSystem,
  type Vec2,
  type VectorNetwork,
} from '../_shared/euclidean'

/** Half-width of the plotted square. */
const LIMIT = 5.5
/** Radius of the rotation handle's track around the moved centroid. */
const KNOB = 1.8
/** Longest drawn arrow, in plot units, so a runaway output stays on the chart. */
const CAP = 2.5
const TRACK = Array.from({ length: 97 }, (_, k) => (2 * Math.PI * k) / 96)
const round = (v: number) => Number(v.toFixed(2))

/** An arrow from p along v scaled by k, its drawn length capped. */
function arrow(p: Vec2, v: Vec2, k: number) {
  const len = Math.hypot(v[0], v[1]) * k
  const s = len > CAP ? (CAP / len) * k : k
  return { from: p, to: [p[0] + s * v[0], p[1] + s * v[1]] as Vec2, magnitude: len }
}

/**
 * The same particle system through the engine's EGNN and through a message-passing network that reads coordinates as
 * plain numbers, both untrained: rotate, reflect and translate the system and compare each network's output on the
 * moved system with its output on the original system moved the same way.
 */
export function EgnnEquivariance() {
  const { values: state, set } = useParams({
    angle: 0.6,
    sx: 1,
    sy: -0.5,
    reflect: false as boolean,
    particles: 5,
    seed: 1,
  })
  const { angle, sx, sy, reflect, particles, seed } = state
  const t = useTokens()

  const system = useMemo(() => particleSystem(seed, particles), [seed, particles])
  const nets = useMemo(() => ({ egnn: egnnNetwork(seed), mpnn: coordinateMpnn(seed) }), [seed])
  const motion: Motion = useMemo(() => ({ angle, reflect, shift: [sx, sy] }), [angle, reflect, sx, sy])
  const checks = useMemo(() => {
    const scaleOf = (net: VectorNetwork) => 1 / Math.max(1e-9, ...net(system).map((v) => Math.hypot(v[0], v[1])))
    return {
      egnn: { ...equivarianceCheck(nets.egnn, system, motion), scale: scaleOf(nets.egnn) },
      mpnn: { ...equivarianceCheck(nets.mpnn, system, motion), scale: scaleOf(nets.mpnn) },
    }
  }, [nets, system, motion])

  const knob = useMemo<Vec2>(() => [sx + KNOB * Math.cos(angle), sy + KNOB * Math.sin(angle)], [sx, sy, angle])
  const panel = useCallback(
    (which: 'egnn' | 'mpnn', title: string) => (fig: Figure) => {
      const c = checks[which]
      const k = 1.2 * c.scale
      const charge = (sign: number) => {
        const idx = system.charges.flatMap((q, i) => (q === sign ? [i] : []))
        return { x: idx.map((i) => c.moved[i][0]), y: idx.map((i) => c.moved[i][1]) }
      }
      return cartesian(
        [
          lines([
            {
              name: 'rotation track',
              x: TRACK.map((a) => sx + KNOB * Math.cos(a)),
              y: TRACK.map((a) => sy + KNOB * Math.sin(a)),
              colour: t.muted,
              dash: 'dashed',
            },
            { name: 'angle', x: [sx, knob[0]], y: [sy, knob[1]], colour: t.muted },
          ]),
          points([
            {
              name: 'original positions',
              x: system.positions.map((p) => p[0]),
              y: system.positions.map((p) => p[1]),
              colour: t.muted,
              size: 5,
            },
          ]),
          vectorField(
            c.turned.map((v, i) => arrow(c.moved[i], v, k)),
            { colour: t.muted, width: 6, head: 12 },
          ),
          vectorField(
            c.onMoved.map((v, i) => arrow(c.moved[i], v, k)),
            { colour: t.fg, width: 1.6, head: 8 },
          ),
          points([
            { name: 'charge +1', ...charge(1), colour: t.tab0, size: 11 },
            { name: 'charge -1', ...charge(-1), colour: t.tab1, size: 11 },
          ]),
        ],
        {
          figure: fig,
          title,
          aspect: 'equal',
          legend: false,
          x: { limits: [-LIMIT, LIMIT], splitLine: false },
          y: { limits: [-LIMIT, LIMIT], splitLine: false },
        },
      )
    },
    [checks, system, sx, sy, knob, t],
  )
  const buildEgnn = useMemo(() => panel('egnn', 'EGNN'), [panel])
  const buildMpnn = useMemo(() => panel('mpnn', 'message passing on raw coordinates'), [panel])

  const handles = (
    <>
      <DraggablePoints
        points={[[sx, sy]]}
        labels={['translation']}
        shape="square"
        colour={t.tab2}
        constrain={inBox([-2.5, 2.5], [-2.5, 2.5])}
        onChange={(pts) => {
          const p = pts[0]
          if (p !== undefined) set({ sx: round(p[0]), sy: round(p[1]) })
        }}
      />
      <DraggablePoints
        points={[knob]}
        labels={['rotation']}
        colour={t.tab2}
        constrain={onCircle([sx, sy], KNOB)}
        onChange={(pts) => {
          const p = pts[0]
          if (p !== undefined) set({ angle: Number(Math.atan2(p[1] - sy, p[0] - sx).toFixed(3)) })
        }}
      />
    </>
  )

  const degrees = ((((angle * 180) / Math.PI) % 360) + 360) % 360
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Moving the input moves an EGNN's output vectors with it"
      controls={
        <>
          <Toggle label="reflect before rotating" value={reflect} onChange={(v) => set({ reflect: v })} />
          <NumberField
            label="particles"
            value={particles}
            onChange={(v) => set({ particles: v })}
            min={3}
            max={8}
            step={1}
            integer
          />
          <NumberField
            label="seed (positions, weights)"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'rotation', value: `${formatNumber(degrees)}°${reflect ? ' after a reflection' : ''}` },
        { label: 'translation', value: `(${formatNumber(sx)}, ${formatNumber(sy)})` },
        { label: 'EGNN: $\\max |f(g \\cdot x) - Q f(x)|$', value: formatNumber(checks.egnn.error) },
        { label: 'raw-coordinate network: $\\max |f(g \\cdot x) - Q f(x)|$', value: formatNumber(checks.mpnn.error) },
      ]}
      caption="Particles of charge $+1$ (blue) and $-1$ (orange), their features one-hot charges, on a fully connected graph. Each panel's network is untrained, with seeded random weights, and outputs one vector per particle. Left: the engine's two-layer EGNN, whose vector is its coordinate update. Right: a message-passing network of the same width whose message function reads the coordinates of both ends of an edge as plain numbers. Drag the square handle to translate the system and the round handle to rotate it about the square; the toggle reflects it first. Grey dots mark the original positions. Ink arrows are each network's output on the moved system, $f(g \cdot x)$. Wide grey arrows are its output on the original system turned by the same rotation and reflection $Q$, which is where an equivariant output must point. For the EGNN the two coincide for every motion and every seed, and the error readout stays at rounding level. For the raw-coordinate network they differ as soon as the system moves. Arrows are scaled to fit and capped in length; the readouts use the true vectors."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildEgnn} overlay={handles} />
        <ResponsiveChart className="min-w-0" square build={buildMpnn} overlay={handles} />
      </div>
    </FigureFrame>
  )
}

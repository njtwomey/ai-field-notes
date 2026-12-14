import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  Readouts,
  ResponsiveChart,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

const ring = (steps: number, radius: number, turn: number) => ({
  xs: Float64Array.from({ length: steps }, (_, i) => radius * Math.cos((turn * i) / (steps - 1))),
  ys: Float64Array.from({ length: steps }, (_, i) => radius * Math.sin((turn * i) / (steps - 1))),
})
// Sphere outline, the near half of the equator (seen edge-on in the (x, z) projection) and the injectivity radius π.
const SPHERE = ring(90, 1, 2 * Math.PI)
const EQUATOR = {
  xs: Float64Array.from({ length: 60 }, (_, i) => Math.cos((Math.PI * i) / 59)),
  ys: new Float64Array(60),
}
const INJECTIVITY = ring(60, Math.PI, 2 * Math.PI)
const VIEW_MODES: { value: 'tangent' | 'retraction'; label: string }[] = [
  { value: 'tangent', label: 'Flat Euclidean step $p + v$ (constraint violation)' },
  { value: 'retraction', label: 'Retraction $R_p(v) = (p+v)/\\|p+v\\|$' },
]

export function RiemannianManifoldsExplorer() {
  const tk = useTokens()
  const [latitude, setLatitude] = useState(0.3) // radians from equator
  const [longitude, setLongitude] = useState(0.0) // radians
  const [velocityAngle, setVelocityAngle] = useState(0.7) // direction in tangent space
  const [velocitySpeed, setVelocitySpeed] = useState(1.2) // speed = geodesic distance
  const [viewMode, setViewMode] = useState<'tangent' | 'retraction'>('tangent')

  // Base point p on unit sphere S² in 3D:
  const p3D = useMemo(() => {
    const x = Math.cos(latitude) * Math.cos(longitude)
    const y = Math.cos(latitude) * Math.sin(longitude)
    const z = Math.sin(latitude)
    return [x, y, z] as [number, number, number]
  }, [latitude, longitude])

  // Orthogonal basis for tangent space T_p S²:
  // e_east (along longitude), e_north (along latitude)
  const basis = useMemo(() => {
    const east = [-Math.sin(longitude), Math.cos(longitude), 0]
    const north = [
      -Math.sin(latitude) * Math.cos(longitude),
      -Math.sin(latitude) * Math.sin(longitude),
      Math.cos(latitude),
    ]
    return { east, north }
  }, [latitude, longitude])

  // Tangent vector v in T_p S²:
  const tangentV = useMemo(() => {
    const vEast = velocitySpeed * Math.cos(velocityAngle)
    const vNorth = velocitySpeed * Math.sin(velocityAngle)
    const vx = vEast * basis.east[0] + vNorth * basis.north[0]
    const vy = vEast * basis.east[1] + vNorth * basis.north[1]
    const vz = vEast * basis.east[2] + vNorth * basis.north[2]
    return {
      vEast,
      vNorth,
      v3D: [vx, vy, vz] as [number, number, number],
      speed: velocitySpeed,
    }
  }, [velocityAngle, velocitySpeed, basis])

  // Geodesic curve via exponential map:
  // On unit sphere: exp_p(t * v) = cos(t * s) * p + sin(t * s) * (v / s)
  const geodesic = useMemo(() => {
    const steps = 40
    const s = tangentV.speed
    if (s < 1e-7) {
      return {
        path3D: [p3D],
        expP: p3D,
        euclidP: p3D,
        retractP: p3D,
      }
    }

    const unitV = [tangentV.v3D[0] / s, tangentV.v3D[1] / s, tangentV.v3D[2] / s]

    const path: [number, number, number][] = []
    for (let i = 0; i <= steps; i++) {
      const t = i / steps
      const cosT = Math.cos(t * s)
      const sinT = Math.sin(t * s)
      const gx = cosT * p3D[0] + sinT * unitV[0]
      const gy = cosT * p3D[1] + sinT * unitV[1]
      const gz = cosT * p3D[2] + sinT * unitV[2]
      path.push([gx, gy, gz])
    }

    const expP = path[steps]

    // Flat Euclidean step: p + v (violates constraint ||x|| = 1)
    const euclidP: [number, number, number] = [
      p3D[0] + tangentV.v3D[0],
      p3D[1] + tangentV.v3D[1],
      p3D[2] + tangentV.v3D[2],
    ]

    // Retraction map: R_p(v) = (p + v) / ||p + v||
    const euclidNorm = Math.sqrt(euclidP[0] ** 2 + euclidP[1] ** 2 + euclidP[2] ** 2)
    const retractP: [number, number, number] = [
      euclidP[0] / euclidNorm,
      euclidP[1] / euclidNorm,
      euclidP[2] / euclidNorm,
    ]

    return { path3D: path, expP, euclidP, retractP }
  }, [p3D, tangentV])

  // Geodesic distance vs Euclidean cord distance
  const geodesicDist = velocitySpeed
  const euclidCordDist = Math.sqrt(
    (geodesic.expP[0] - p3D[0]) ** 2 + (geodesic.expP[1] - p3D[1]) ** 2 + (geodesic.expP[2] - p3D[2]) ** 2,
  )

  const euclidTangentDist = Math.sqrt(
    (geodesic.euclidP[0] - p3D[0]) ** 2 + (geodesic.euclidP[1] - p3D[1]) ** 2 + (geodesic.euclidP[2] - p3D[2]) ** 2,
  )

  const euclidConstraintViolation =
    Math.sqrt(geodesic.euclidP[0] ** 2 + geodesic.euclidP[1] ** 2 + geodesic.euclidP[2] ** 2) - 1.0

  const retractionError = Math.sqrt(
    (geodesic.retractP[0] - geodesic.expP[0]) ** 2 +
      (geodesic.retractP[1] - geodesic.expP[1]) ** 2 +
      (geodesic.retractP[2] - geodesic.expP[2]) ** 2,
  )

  const buildSphere = useCallback(
    (fig: Figure) => {
      const marks: PointSet[] = [
        { name: 'base point $p$', x: [p3D[0]], y: [p3D[2]], colour: tk.tab1, size: 9 },
        { name: '$\\exp_p(v)$', x: [geodesic.expP[0]], y: [geodesic.expP[2]], colour: tk.fg, size: 8 },
        viewMode === 'tangent'
          ? {
              name: 'flat step $p + v$ (violates constraint)',
              x: [geodesic.euclidP[0]],
              y: [geodesic.euclidP[2]],
              colour: tk.tab2,
              size: 7,
            }
          : {
              name: 'retraction $R_p(v)$',
              x: [geodesic.retractP[0]],
              y: [geodesic.retractP[2]],
              colour: tk.tab3,
              size: 8,
            },
      ]
      const curves: Curve[] = [
        { name: 'sphere boundary $S^2$', x: SPHERE.xs, y: SPHERE.ys, colour: tk.muted, dash: 'dashed', width: 1 },
        { name: 'equator', x: EQUATOR.xs, y: EQUATOR.ys, colour: tk.muted, width: 1 },
        {
          name: 'geodesic arc $\\exp_p(tv)$',
          x: geodesic.path3D.map((pt) => pt[0]),
          y: geodesic.path3D.map((pt) => pt[2]),
          colour: tk.fg,
        },
        ...(viewMode === 'tangent'
          ? [
              {
                name: 'tangent vector $v$ in ambient $\\mathbb{R}^3$',
                x: [p3D[0], geodesic.euclidP[0]],
                y: [p3D[2], geodesic.euclidP[2]],
                colour: tk.tab2,
                dash: 'dashed' as const,
              },
            ]
          : []),
      ]
      return cartesian([lines(curves), points(marks)], {
        figure: fig,
        title: 'geodesic $\\exp_p(v)$ on unit sphere $S^2$',
        aspect: 'equal',
        x: { label: 'ambient $x$', limits: [-1.4, 1.4] },
        y: { label: 'ambient $z$ (vertical axis)', limits: [-1.4, 1.4] },
      })
    },
    [p3D, geodesic, viewMode, tk],
  )
  const buildTangent = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$v_{\\text{east}}$ axis', x: [-2.5, 2.5], y: [0, 0], colour: tk.muted, dash: 'dashed', width: 1 },
            { name: '$v_{\\text{north}}$ axis', x: [0, 0], y: [-2.5, 2.5], colour: tk.muted, dash: 'dashed', width: 1 },
            {
              name: 'injectivity radius $r = \\pi$',
              x: INJECTIVITY.xs,
              y: INJECTIVITY.ys,
              colour: tk.muted,
              dash: 'dashed',
              width: 1,
            },
            { name: 'tangent vector $v$', x: [0, tangentV.vEast], y: [0, tangentV.vNorth], colour: tk.fg },
          ]),
        ],
        {
          figure: fig,
          title: 'tangent space $T_p S^2$ (flat coordinate plane)',
          aspect: 'equal',
          x: { label: 'tangent velocity $v_{\\text{east}}$', limits: [-2.5, 2.5] },
          y: { label: 'tangent velocity $v_{\\text{north}}$', limits: [-2.5, 2.5] },
        },
      ),
    [tangentV, tk],
  )

  const groups = [
    {
      title: 'geodesic metric quantities',
      items: [
        {
          label: 'intrinsic geodesic distance $d_M(p, \\exp_p(v))$',
          value: `${fmt(geodesicDist, 3)} rad`,
        },
        { label: 'Euclidean chord length in $\\mathbb{R}^3$', value: fmt(euclidCordDist, 3) },
        { label: 'chord-to-arc contraction', value: `${fmt((1 - euclidCordDist / geodesicDist) * 100, 1)}%` },
      ],
    },
    {
      title: 'approximation errors',
      items: [
        { label: 'Euclidean tangent step norm', value: fmt(euclidTangentDist, 3) },
        { label: 'Euclidean constraint violation ($\\|p+v\\| - 1$)', value: fmt(euclidConstraintViolation, 4) },
        { label: 'retraction approximation error $\\|R_p(v) - \\exp_p(v)\\|$', value: fmt(retractionError, 4) },
      ],
    },
  ]

  return (
    <FigureFrame
      title="Riemannian manifold: tangent space, geodesics, and exponential map"
      purpose="Visualizes how the exponential map $\exp_p(v)$ maps flat tangent vectors $v \in T_p M$ onto intrinsic geodesic curves on the manifold, contrasting exact geodesics against flat Euclidean steps and first-order retractions."
      width="fill"
      height="auto"
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="Vector speed $\|v\|$ (geodesic arc length)"
              value={velocitySpeed}
              onChange={setVelocitySpeed}
              min={0.1}
              max={2.5}
              step={0.05}
            />
            <NumberField
              label="Vector direction angle (rad)"
              value={velocityAngle}
              onChange={setVelocityAngle}
              min={0.0}
              max={Math.PI * 2}
              step={0.05}
            />
            <Select
              width="fill"
              label="Comparison overlay"
              value={viewMode}
              onChange={setViewMode}
              options={VIEW_MODES}
            />
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="Base latitude $\phi$ (rad)"
              value={latitude}
              onChange={setLatitude}
              min={-1.2}
              max={1.2}
              step={0.05}
            />
            <NumberField
              label="Base longitude $\theta$ (rad)"
              value={longitude}
              onChange={setLongitude}
              min={-Math.PI}
              max={Math.PI}
              step={0.1}
            />
          </div>
        </div>
      }
      caption="Riemannian geometry on the unit sphere $S^2$. Left: the sphere seen side on (ambient $x$ across, $z$ up). The orange point is the base point $p$; the ink curve is the geodesic $\exp_p(tv)$ traced by the tangent vector $v$, ending at the ink point $\exp_p(v)$. The comparison overlay adds either the green flat Euclidean step $p + v$, which leaves the sphere, or the amber retraction $R_p(v) = (p + v)/\|p + v\|$ used in Riemannian SGD. Right: the flat tangent space $T_p S^2$ with inner product $g_p = I$; drag the tip of $v$ to set its direction and length. The dashed grey circle marks the injectivity radius $\pi$."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart square build={buildSphere} />
        <ResponsiveChart
          square
          build={buildTangent}
          overlay={
            <DraggablePoints
              points={[[tangentV.vEast, tangentV.vNorth]]}
              onChange={(next) => {
                const p = next[0]
                if (p === undefined) return
                const [ve, vn] = p
                const speed = Math.max(0.1, Math.min(2.5, Math.sqrt(ve * ve + vn * vn)))
                const angle = (Math.atan2(vn, ve) + 2 * Math.PI) % (2 * Math.PI)
                setVelocitySpeed(speed)
                setVelocityAngle(angle)
              }}
              colour="var(--wb-fg, #0a0a0a)"
              labels={[`v: ||v|| = ${fmt(tangentV.speed, 2)}`]}
            />
          }
        />
      </div>
      <div className="mt-3 flex flex-col gap-3">
        {groups.map((g) => (
          <div key={g.title} className="flex flex-col gap-1">
            <span className="text-xs font-medium text-muted-foreground">{g.title}</span>
            <Readouts items={g.items} />
          </div>
        ))}
      </div>
    </FigureFrame>
  )
}

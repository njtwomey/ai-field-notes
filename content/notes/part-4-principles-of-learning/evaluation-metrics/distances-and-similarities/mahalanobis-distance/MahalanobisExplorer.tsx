import { useCallback, useMemo, useState } from 'react'
import { squaredMahalanobis } from 'omai-engine/covariance'
import { eigh, inv, sqrtm } from 'omai-engine/numerics/linalg'
import { Generator } from 'omai-engine/random'
import { matmul, toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  NumberField,
  Readouts,
  ResponsiveChart,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Vec2 = [number, number]
type Preset = 'correlated' | 'negative' | 'anisotropic' | 'isotropic'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

/** 90 seeded standard normal draws in the plane: the whitened cloud, mapped into data space by Σ^(1/2). */
const STANDARD_NORMAL_SAMPLES = toArray(new Generator(42).normal([90, 2])) as Vec2[]
const WHITE_X = STANDARD_NORMAL_SAMPLES.map((p) => p[0])
const WHITE_Y = STANDARD_NORMAL_SAMPLES.map((p) => p[1])

/** The distribution's mean: fixed at the origin, so it is a constant, not state. */
const MU: Vec2 = [0, 0]
const RINGS = [1, 2, 3]
const STEPS = 90
const PHI = Array.from({ length: STEPS }, (_, i) => (2 * Math.PI * i) / (STEPS - 1))
const LIMITS: [number, number] = [-4.2, 4.2]

const PRESETS: { value: Preset; label: string }[] = [
  { value: 'correlated', label: 'High positive correlation ($\\rho = 0.85$)' },
  { value: 'negative', label: 'Strong negative correlation ($\\rho = -0.80$)' },
  { value: 'anisotropic', label: 'Uncorrelated anisotropic ($\\sigma_x \\gg \\sigma_y$)' },
  { value: 'isotropic', label: 'Standard isotropic (spherical)' },
]
const PRESET_VALUES: Record<Preset, { sx: number; sy: number; rho: number; a: Vec2; b: Vec2 }> = {
  correlated: { sx: 2.0, sy: 1.0, rho: 0.85, a: [2.3, 1.1], b: [0.3, 1.4] },
  negative: { sx: 1.8, sy: 1.2, rho: -0.8, a: [2.0, -1.2], b: [0.4, 1.4] },
  anisotropic: { sx: 2.4, sy: 0.7, rho: 0.0, a: [2.2, 0.2], b: [0.2, 1.2] },
  isotropic: { sx: 1.5, sy: 1.5, rho: 0.0, a: [1.8, 0.4], b: [0.4, 1.5] },
}

export function MahalanobisExplorer() {
  const tk = useTokens()
  const slot = [tk.tab0, tk.tab1, tk.tab2, tk.tab3, tk.tab4, tk.tab5, tk.tab6]
  const [sigmaX, setSigmaX] = useState(1.8)
  const [sigmaY, setSigmaY] = useState(0.9)
  const [rho, setRho] = useState(0.8)
  const [pointA, setPointA] = useState<Vec2>([2.2, 1.0])
  const [pointB, setPointB] = useState<Vec2>([0.2, 1.4])

  // Covariance Σ, its eigendecomposition (ascending eigenvalues, eigenvectors as columns), Σ^(-1), Σ^(1/2), Σ^(-1/2).
  const { lambda1, lambda2, v1, v2, precision, sqrtCov, invSqrtCov } = useMemo(() => {
    const sxy = rho * sigmaX * sigmaY
    const cov = [
      [sigmaX * sigmaX, sxy],
      [sxy, sigmaY * sigmaY],
    ]
    const { eigenvalues, eigenvectors } = eigh(cov)
    const vals = toFlat(eigenvalues)
    const vecs = toArray(eigenvectors) as number[][]
    const root = sqrtm(cov)
    return {
      lambda1: vals[1],
      lambda2: vals[0],
      v1: [vecs[0][1], vecs[1][1]] as Vec2,
      v2: [vecs[0][0], vecs[1][0]] as Vec2,
      precision: toArray(inv(cov)) as number[][],
      sqrtCov: root,
      invSqrtCov: inv(root),
    }
  }, [sigmaX, sigmaY, rho])

  const calcDistances = useCallback(
    (pt: Vec2) => {
      const d: Vec2 = [pt[0] - MU[0], pt[1] - MU[1]]
      const euc = Math.hypot(d[0], d[1])
      const mah = Math.sqrt(Math.max(0, squaredMahalanobis([pt], [...MU], precision)[0]))
      // Whitened coordinate z = Σ^(-1/2) d
      const z = toFlat(matmul(invSqrtCov, d))
      return { euc, mah, z: [z[0], z[1]] as Vec2 }
    },
    [precision, invSqrtCov],
  )

  const distA = useMemo(() => calcDistances(pointA), [pointA, calcDistances])
  const distB = useMemo(() => calcDistances(pointB), [pointB, calcDistances])

  // Inversion detection
  const hasInversion =
    (distA.euc > distB.euc && distA.mah < distB.mah) || (distA.euc < distB.euc && distA.mah > distB.mah)

  // Covariance ellipses at 1, 2 and 3 standard deviations, along the eigenvectors.
  const ellipses = useMemo(
    () =>
      RINGS.map((k) => {
        const c1 = PHI.map((p) => k * Math.sqrt(lambda1) * Math.cos(p))
        const c2 = PHI.map((p) => k * Math.sqrt(lambda2) * Math.sin(p))
        return {
          k,
          x: PHI.map((_, i) => MU[0] + c1[i] * v1[0] + c2[i] * v2[0]),
          y: PHI.map((_, i) => MU[1] + c1[i] * v1[1] + c2[i] * v2[1]),
        }
      }),
    [lambda1, lambda2, v1, v2],
  )

  // Sample cloud in data space: x = μ + Σ^(1/2) z
  const dataCloud = useMemo(() => {
    const xs = toArray(matmul(STANDARD_NORMAL_SAMPLES, sqrtCov)) as number[][]
    return { x: xs.map((p) => MU[0] + p[0]), y: xs.map((p) => MU[1] + p[1]) }
  }, [sqrtCov])

  const muted: Partial<Curve> = { colour: tk.muted, width: 1, opacity: 0.7 }
  const thin: Partial<Curve> = { width: 1, opacity: 0.45 }

  const buildData = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$x_1$ axis', x: [-4, 4], y: [0, 0], ...muted, dash: 'dashed' },
            { name: '$x_2$ axis', x: [0, 0], y: [-4, 4], ...muted, dash: 'dashed' },
            ...ellipses.map((el, i) => ({
              name: `${el.k}$\\sigma$ contour`,
              x: el.x,
              y: el.y,
              colour: slot[i],
              ...thin,
              dash: el.k > 1 ? ('dashed' as const) : ('solid' as const),
            })),
            {
              name: 'Major axis',
              x: [-2.5 * Math.sqrt(lambda1) * v1[0], 2.5 * Math.sqrt(lambda1) * v1[0]],
              y: [-2.5 * Math.sqrt(lambda1) * v1[1], 2.5 * Math.sqrt(lambda1) * v1[1]],
              ...muted,
            },
            {
              name: 'Minor axis',
              x: [-2.5 * Math.sqrt(lambda2) * v2[0], 2.5 * Math.sqrt(lambda2) * v2[0]],
              y: [-2.5 * Math.sqrt(lambda2) * v2[1], 2.5 * Math.sqrt(lambda2) * v2[1]],
              ...muted,
            },
          ]),
          points([{ name: 'Sample cloud', x: dataCloud.x, y: dataCloud.y, size: 4, colour: tk.muted, opacity: 0.7 }]),
          points([{ name: 'Mean $\\mu$', x: [MU[0]], y: [MU[1]], size: 7, colour: slot[3] }]),
          lines([
            { name: 'Chord to A', x: [MU[0], pointA[0]], y: [MU[1], pointA[1]], colour: slot[4], ...thin },
            {
              name: 'Chord to B',
              x: [MU[0], pointB[0]],
              y: [MU[1], pointB[1]],
              colour: slot[5],
              ...thin,
              dash: 'dashed',
            },
          ]),
          points([
            { name: 'Point A', x: [pointA[0]], y: [pointA[1]], size: 10, colour: tk.fg },
            { name: 'Point B', x: [pointB[0]], y: [pointB[1]], size: 10, colour: slot[6] },
            {
              x: [pointA[0], pointB[0]],
              y: [pointA[1], pointB[1]],
              labels: [
                `A: $d_E$ = ${fmt(distA.euc, 2)}, $D_M$ = ${fmt(distA.mah, 2)}`,
                `B: $d_E$ = ${fmt(distB.euc, 2)}, $D_M$ = ${fmt(distB.mah, 2)}`,
              ],
              symbol: 'none',
              labelOffset: [6, -12],
              labelColour: tk.fg,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Original data space (correlated)',
          aspect: 'equal',
          x: { label: '$x_1$', limits: LIMITS },
          y: { label: '$x_2$', limits: LIMITS },
        },
      ),
    // slot, muted and thin are derived from tk.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [ellipses, lambda1, lambda2, v1, v2, dataCloud, pointA, pointB, distA, distB, tk],
  )

  const buildWhite = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$z_1$ axis', x: [-4, 4], y: [0, 0], ...muted, dash: 'dashed' },
            { name: '$z_2$ axis', x: [0, 0], y: [-4, 4], ...muted, dash: 'dashed' },
            ...RINGS.map((k, i) => ({
              name: `${k}$\\sigma$ circle`,
              x: PHI.map((p) => k * Math.cos(p)),
              y: PHI.map((p) => k * Math.sin(p)),
              colour: slot[i],
              ...thin,
              dash: k > 1 ? ('dashed' as const) : ('solid' as const),
            })),
          ]),
          points([{ name: 'Whitened cloud', x: WHITE_X, y: WHITE_Y, size: 4, colour: tk.muted, opacity: 0.7 }]),
          points([{ name: 'Origin', x: [0], y: [0], size: 7, colour: slot[3] }]),
          lines([
            { name: 'Whitened chord A', x: [0, distA.z[0]], y: [0, distA.z[1]], colour: slot[4], ...thin },
            {
              name: 'Whitened chord B',
              x: [0, distB.z[0]],
              y: [0, distB.z[1]],
              colour: slot[5],
              ...thin,
              dash: 'dashed',
            },
          ]),
          points([
            { name: 'Point A (whitened)', x: [distA.z[0]], y: [distA.z[1]], size: 10, colour: tk.fg },
            { name: 'Point B (whitened)', x: [distB.z[0]], y: [distB.z[1]], size: 10, colour: slot[6] },
          ]),
        ],
        {
          figure: fig,
          title: 'Whitened space (isotropic)',
          aspect: 'equal',
          x: { label: '$z_1$ (whitened)', limits: LIMITS },
          y: { label: '$z_2$ (whitened)', limits: LIMITS },
        },
      ),
    // slot, muted and thin are derived from tk.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [distA, distB, tk],
  )

  const preset: Preset =
    rho > 0.6
      ? 'correlated'
      : rho < -0.6
        ? 'negative'
        : Math.abs(rho) < 0.1 && Math.abs(sigmaX - sigmaY) > 0.8
          ? 'anisotropic'
          : 'isotropic'
  const applyPreset = (val: Preset) => {
    const p = PRESET_VALUES[val]
    setSigmaX(p.sx)
    setSigmaY(p.sy)
    setRho(p.rho)
    setPointA(p.a)
    setPointB(p.b)
  }

  const groups: { title: string; items: { label: string; value: string }[] }[] = [
    {
      title: 'Point A measurements',
      items: [
        { label: 'Euclidean distance $d_E(\\mu, A)$', value: fmt(distA.euc, 3) },
        { label: 'Mahalanobis distance $D_M(\\mu, A)$', value: fmt(distA.mah, 3) },
        { label: 'whitened coordinate $z_A$', value: `(${fmt(distA.z[0], 2)}, ${fmt(distA.z[1], 2)})` },
      ],
    },
    {
      title: 'Point B measurements',
      items: [
        { label: 'Euclidean distance $d_E(\\mu, B)$', value: fmt(distB.euc, 3) },
        { label: 'Mahalanobis distance $D_M(\\mu, B)$', value: fmt(distB.mah, 3) },
        { label: 'whitened coordinate $z_B$', value: `(${fmt(distB.z[0], 2)}, ${fmt(distB.z[1], 2)})` },
      ],
    },
    {
      title: 'Nearest neighbour status',
      items: [
        { label: 'Euclidean nearest', value: distA.euc < distB.euc ? 'Point A' : 'Point B' },
        { label: 'Mahalanobis nearest', value: distA.mah < distB.mah ? 'Point A' : 'Point B' },
        {
          label: 'geometric insight',
          value: hasInversion
            ? 'Inversion: high variance axis dampens Mahalanobis distance'
            : 'Consistent: both metrics agree on nearest point',
        },
      ],
    },
  ]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Mahalanobis distance and statistical whitening"
      purpose="Visualise how Mahalanobis distance measures deviation in units of standard deviation along covariance axes, and how the whitening transformation z = Σ^(-1/2)(x - μ) maps ellipses to isotropic Euclidean circles."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel columns={3}>
            <NumberField
              label="$\sigma_x$ (scale 1)"
              value={sigmaX}
              min={0.5}
              max={2.5}
              step={0.1}
              onChange={setSigmaX}
            />
            <NumberField
              label="$\sigma_y$ (scale 2)"
              value={sigmaY}
              min={0.5}
              max={2.5}
              step={0.1}
              onChange={setSigmaY}
            />
            <NumberField label="correlation $\rho$" value={rho} min={-0.92} max={0.92} step={0.04} onChange={setRho} />
          </ControlPanel>
          <div className="flex flex-wrap items-end gap-4">
            <Select label="preset geometry" options={PRESETS} value={preset} onChange={applyPreset} />
            <Readouts
              items={[
                { label: 'eigenvalues $(\\lambda_1, \\lambda_2)$', value: `(${fmt(lambda1, 2)}, ${fmt(lambda2, 2)})` },
                {
                  label: 'ranking status',
                  value: hasInversion ? 'Inverted: Euclidean and Mahalanobis orders differ' : 'Consistent ranking',
                },
              ]}
            />
          </div>
        </div>
      }
      caption="Left: Data space with covariance ellipse contours at $1\sigma$, $2\sigma$, and $3\sigma$. Draggable test points A and B illustrate how Euclidean distance can severely misjudge likelihood under correlated or anisotropic variance. Right: Whitened space $z = \Sigma^{-1/2}(x - \mu)$. Here, covariance is rotated and normalised to the identity matrix, turning ellipses into standard concentric circles where Euclidean distance exactly equals Mahalanobis distance."
    >
      <div className="flex flex-col gap-4">
        <div className="grid gap-4 md:grid-cols-2">
          <ResponsiveChart
            className="min-w-0"
            square
            build={buildData}
            overlay={
              <>
                <DraggablePoints
                  points={[pointA]}
                  onChange={(pts) => {
                    const p = pts[0]
                    if (p) setPointA([p[0], p[1]])
                  }}
                  colour={tk.tab7}
                  labels={['point A']}
                />
                <DraggablePoints
                  points={[pointB]}
                  onChange={(pts) => {
                    const p = pts[0]
                    if (p) setPointB([p[0], p[1]])
                  }}
                  colour={slot[6]}
                  labels={['point B']}
                />
              </>
            }
          />
          <ResponsiveChart className="min-w-0" square build={buildWhite} />
        </div>
        <div className="grid gap-3 md:grid-cols-3">
          {groups.map((g) => (
            <div key={g.title} className="flex flex-col gap-1.5">
              <span className="text-xs font-medium text-muted-foreground">{g.title}</span>
              <Readouts items={g.items} />
            </div>
          ))}
        </div>
      </div>
    </FigureFrame>
  )
}

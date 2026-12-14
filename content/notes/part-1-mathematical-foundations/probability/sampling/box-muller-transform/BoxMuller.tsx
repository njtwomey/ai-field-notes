import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

type Vec2 = [number, number]

/** Bands of u₁ that map to rings of the Gaussian plane: small u₁ gives a large radius. */
const BANDS = [1 / 3, 2 / 3, 1]
const BAND_NAMES = ['u₁ ≤ 1/3', '1/3 < u₁ ≤ 2/3', 'u₁ > 2/3']
const band = (u1: number) => BANDS.findIndex((b) => u1 <= b)

const boxMuller = ([u1, u2]: Vec2): Vec2 => {
  const r = Math.sqrt(-2 * Math.log(u1))
  return [r * Math.cos(2 * Math.PI * u2), r * Math.sin(2 * Math.PI * u2)]
}

/** The inverse map: u₁ = exp(−r²/2), u₂ = angle / 2π. */
const inverse = ([z1, z2]: Vec2): Vec2 => {
  const u1 = Math.exp(-(z1 * z1 + z2 * z2) / 2)
  const angle = Math.atan2(z2, z1) / (2 * Math.PI)
  return [u1, angle < 0 ? angle + 1 : angle]
}

const clampU = (v: number) => Math.min(Math.max(v, 0.002), 0.998)

const ANGLES = toFlat(linspace(0, 2 * Math.PI, 97))
const circle = (r: number, name: string) => ({
  name,
  x: ANGLES.map((a) => r * Math.cos(a)),
  y: ANGLES.map((a) => r * Math.sin(a)),
})
// The radii that the band edges u₁ = 1/3 and u₁ = 2/3 map to.
const RINGS = [
  circle(Math.sqrt(-2 * Math.log(2 / 3)), 'r at u₁ = 2/3'),
  circle(Math.sqrt(2 * Math.log(3)), 'r at u₁ = 1/3'),
]
/** Each band of u₁ in its own colour and marker. */
const SHAPES = ['circle', 'rect', 'triangle']
const bandColour = (t: Tokens, k: number) => [t.tab0, t.tab1, t.tab2][k] ?? t.fg

/** Uniform pairs in the unit square on the left, their Box–Muller images on the right, coloured by the band of u₁. */
export function BoxMuller() {
  const tk = useTokens()
  // The number of pairs is held as log10 n, shown and typed as n.
  const { values: state, set } = useParams({ logN: 3 })
  const [u, setU] = useState<Vec2>([0.25, 0.1])

  const { uniforms, normals, moments } = useMemo(() => {
    const n = Math.round(10 ** state.logN)
    const r = new Generator(5)
    const us: Vec2[] = Array.from({ length: n }, () => [Math.max(item(r.uniform([])), 1e-12), item(r.uniform([]))])
    const zs = us.map(boxMuller)
    const groups = us.map(([u1]) => band(u1))
    const m = zs.reduce((s, z) => s + z[0], 0) / n
    const v = zs.reduce((s, z) => s + (z[0] - m) ** 2, 0) / (n - 1)
    const c = zs.reduce((s, z) => s + z[0] * z[1], 0) / n
    const byBand = (pts: Vec2[]) =>
      BAND_NAMES.map((name, k) => ({
        name,
        k,
        x: pts.filter((_, i) => groups[i] === k).map((p) => p[0]),
        y: pts.filter((_, i) => groups[i] === k).map((p) => p[1]),
      })).filter((g) => g.x.length > 0)
    return { uniforms: byBand(us), normals: byBand(zs), moments: { mean: m, variance: v, product: c } }
  }, [state.logN])

  const z = boxMuller(u)

  const cloud = useCallback(
    (sets: typeof uniforms) =>
      points(
        sets.map((g) => ({ name: g.name, x: g.x, y: g.y, colour: bandColour(tk, g.k), symbol: SHAPES[g.k], size: 4 })),
      ),
    [tk],
  )

  const buildUniforms = useCallback(
    (fig: Figure) =>
      cartesian([cloud(uniforms)], {
        figure: fig,
        aspect: 'equal',
        x: { label: 'u₁', limits: [0, 1] },
        y: { label: 'u₂', limits: [0, 1] },
      }),
    [cloud, uniforms],
  )

  const buildNormals = useCallback(
    (fig: Figure) =>
      cartesian(
        [cloud(normals), lines(RINGS.map((g) => ({ ...g, colour: tk.muted, width: 1, dash: 'dashed' as const })))],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'z₁', limits: [-4, 4] },
          y: { label: 'z₂', limits: [-4, 4] },
        },
      ),
    [cloud, normals, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Two uniforms in, two Gaussians out"
      caption="Each uniform pair $(u_1, u_2)$ on the left maps to one point on the right. The band of $u_1$ sets the ring: small $u_1$ gives a large radius $\sqrt{-2 \log u_1}$. The second uniform $u_2$ sets the angle $2\pi u_2$. The dashed circles are the images of $u_1 = 1/3$ and $u_1 = 2/3$. Drag the amber point on either side to see where a single pair goes."
      controls={
        <NumberField
          label="pairs"
          value={10 ** state.logN}
          onChange={(v) => set({ logN: Math.min(3.5, Math.max(2, Math.log10(v))) })}
          min={100}
          max={10 ** 3.5}
          log
          format={(v) => Math.round(v).toLocaleString()}
        />
      }
      readouts={[
        { label: '(u₁, u₂)', value: `(${formatNumber(u[0])}, ${formatNumber(u[1])})` },
        { label: 'radius √(−2 log u₁)', value: formatNumber(Math.hypot(z[0], z[1])) },
        { label: '(z₁, z₂)', value: `(${formatNumber(z[0])}, ${formatNumber(z[1])})` },
        { label: 'sample mean of z₁', value: formatNumber(moments.mean) },
        { label: 'sample variance of z₁', value: formatNumber(moments.variance) },
        { label: 'mean of z₁z₂', value: formatNumber(moments.product) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildUniforms}
          overlay={
            <DraggablePoints
              points={[u]}
              labels={['(u₁, u₂)']}
              colour={tk.tab3}
              constrain={inBox([0.002, 0.998], [0.002, 0.998])}
              onChange={([p]) => {
                if (p) setU([clampU(p[0]), clampU(p[1])])
              }}
            />
          }
        />
        <ResponsiveChart
          square
          build={buildNormals}
          overlay={
            <DraggablePoints
              points={[z]}
              labels={['(z₁, z₂)']}
              colour={tk.tab3}
              onChange={([p]) => {
                if (!p) return
                const [u1, u2] = inverse([p[0], p[1]])
                setU([clampU(u1), clampU(u2)])
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

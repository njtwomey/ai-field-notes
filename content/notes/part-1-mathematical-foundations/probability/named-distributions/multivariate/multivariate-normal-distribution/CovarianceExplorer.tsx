import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { eigh } from 'omai-engine/numerics/linalg'
import { key, normal } from 'omai-engine/random'
import { linspace, toArray, toFlat } from 'omai-engine/tensor'

type Vec2 = [number, number]

const N = 400
// Fixed standard-normal pairs z; every sample is μ + R D z, so any change deforms the same cloud smoothly.
const Z = toArray(normal(key(3), [N, 2])) as Vec2[]

/** The eigenpairs of a symmetric 2 × 2 matrix, the larger eigenvalue first (omai's `eigh` is ascending, by columns). */
function eigenpairs(m: number[][]): { values: Vec2; vectors: [Vec2, Vec2] } {
  const { eigenvalues, eigenvectors } = eigh(m)
  const [small, large] = toFlat(eigenvalues)
  const v = toArray(eigenvectors) as number[][]
  return {
    values: [large, small],
    vectors: [
      [v[0][1], v[1][1]],
      [v[0][0], v[1][0]],
    ],
  }
}
const ANGLES = toFlat(linspace(0, 2 * Math.PI, 97))
const RANGE: [number, number] = [-6, 6]
const SD = { min: 0.2, max: 3, step: 0.05 }
/** The axis handles sit on the 2σ contour, where the tips are clear of the densest samples. */
const TIP = 2

type View = 'principal' | 'marginal'

const radians = (deg: number) => (deg * Math.PI) / 180
const degrees = (rad: number) => ((((rad * 180) / Math.PI) % 360) + 360) % 360

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
/** A value rounded to a multiple of step, the step of its field. */
const snap = (v: number, step: number) => Number((Math.round(v / step) * step).toFixed(4))
const sd = (v: number) => snap(clamp(v, SD.min, SD.max), SD.step)
const centre = (v: number) => snap(clamp(v, -3, 3), 0.1)
const angle = (deg: number) => clamp(Math.round(deg), 0, 359)

/**
 * Samples and 1σ, 2σ contours of a bivariate Gaussian. The shape is stored in principal form, Σ = R(θ) diag(a², b²) R(θ)ᵀ:
 * two perpendicular axes with standard deviations a and b. Their tips are draggable, so the reader stretches and turns
 * the principal axes directly; the marginal view shows the same Σ as σ₁, σ₂ and ρ.
 */
export function CovarianceExplorer() {
  const tk = useTokens()
  const { values: state, set } = useParams({ view: 'principal' as View, mx: 0, my: 0, a: 1.6, b: 0.6, theta: 30 })
  const a = { value: state.a, set: (v: number) => set({ a: sd(v) }) }
  const b = { value: state.b, set: (v: number) => set({ b: sd(v) }) }
  const theta = { value: state.theta, set: (v: number) => set({ theta: angle(v) }) }

  const t = radians(theta.value)
  const u1: Vec2 = [Math.cos(t), Math.sin(t)]
  const u2: Vec2 = [-Math.sin(t), Math.cos(t)]
  const [a2, b2] = [a.value ** 2, b.value ** 2]
  // Σ = a² u₁u₁ᵀ + b² u₂u₂ᵀ.
  const s11 = a2 * u1[0] ** 2 + b2 * u2[0] ** 2
  const s22 = a2 * u1[1] ** 2 + b2 * u2[1] ** 2
  const s12 = a2 * u1[0] * u1[1] + b2 * u2[0] * u2[1]
  const sigma1 = Math.sqrt(s11)
  const sigma2 = Math.sqrt(s22)
  const rho = s12 / (sigma1 * sigma2)

  const { cloud, contours, inside, mu, tip1, tip2 } = useMemo(() => {
    // x = μ + a z₁ u₁ + b z₂ u₂, a square root of Σ that keeps the principal axes explicit.
    const map = (p: number, q: number): Vec2 => [
      state.mx + a.value * p * u1[0] + b.value * q * u2[0],
      state.my + a.value * p * u1[1] + b.value * q * u2[1],
    ]
    const pts = Z.map(([p, q]) => map(p, q))
    // A sample lies inside the radius-r contour when its z has length below r (Mahalanobis distance = ‖z‖).
    const inside = [1, 2].map((r) => Z.filter(([p, q]) => p * p + q * q < r * r).length / N)
    const contour = (r: number) => {
      const ring = ANGLES.map((s) => map(r * Math.cos(s), r * Math.sin(s)))
      return { x: ring.map((p) => p[0]), y: ring.map((p) => p[1]) }
    }
    const mu: Vec2 = [state.mx, state.my]
    const tip1: Vec2 = [state.mx + TIP * a.value * u1[0], state.my + TIP * a.value * u1[1]]
    const tip2: Vec2 = [state.mx + TIP * b.value * u2[0], state.my + TIP * b.value * u2[1]]
    const cloud = { x: pts.map((p) => p[0]), y: pts.map((p) => p[1]) }
    return { cloud, contours: [contour(1), contour(2)], inside, mu, tip1, tip2 }
    // u₁ and u₂ are derived from θ, so θ covers them.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [a.value, b.value, theta.value, state.mx, state.my])

  // Marginal sliders rebuild Σ from σ₁, σ₂, ρ and convert back to principal form. The eigenvector nearer the current
  // axis 1 stays axis 1, so a small slider change never swaps the axes' roles.
  const setMarginal = (next: { s1?: number; s2?: number; r?: number }) => {
    const n1 = next.s1 ?? sigma1
    const n2 = next.s2 ?? sigma2
    const nr = next.r ?? rho
    const {
      values: [l1, l2],
      vectors: [v1, v2],
    } = eigenpairs([
      [n1 * n1, nr * n1 * n2],
      [nr * n1 * n2, n2 * n2],
    ])
    const keepFirst = Math.abs(v1[0] * u1[0] + v1[1] * u1[1]) >= Math.abs(v2[0] * u1[0] + v2[1] * u1[1])
    const [axis, sdA, sdB] = keepFirst ? [v1, l1, l2] : [v2, l2, l1]
    // Point axis 1 the same way as before, so θ moves continuously.
    const sign = axis[0] * u1[0] + axis[1] * u1[1] < 0 ? -1 : 1
    set({
      a: sd(Math.sqrt(Math.max(sdA, 0))),
      b: sd(Math.sqrt(Math.max(sdB, 0))),
      theta: angle(degrees(Math.atan2(sign * axis[1], sign * axis[0]))),
    })
  }

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'samples', ...cloud, colour: tk.tab0, size: 5 }]),
          lines([
            { name: '1σ contour', ...contours[0], colour: tk.tab1 },
            { name: '2σ contour', ...contours[1], colour: tk.tab1, dash: 'dashed' },
          ]),
          vectorField(
            [
              { from: mu, to: tip1, magnitude: 1 },
              { from: mu, to: tip2, magnitude: 1 },
            ],
            { colour: tk.fg, head: 10, width: 2 },
          ),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: RANGE }, y: { label: 'x₂', limits: RANGE } },
      ),
    [cloud, contours, mu, tip1, tip2, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Covariance as shape"
      caption="Each sample is $\mu + a z_1 u_1 + b z_2 u_2$ for a fixed set of standard-normal pairs $z$: the cloud is stretched by $a$ along the principal axis $u_1$ and by $b$ along the perpendicular axis $u_2$. Drag the tips of the two axes to stretch and turn them, or drag the mean. The contours are the points at Mahalanobis distance 1 (solid) and 2 (dashed), holding about 39% and 86% of the mass in two dimensions. Switch to the marginal sliders to set the same covariance through $\sigma_1$, $\sigma_2$ and $\rho$ instead."
      controls={
        <>
          <Choice
            label="sliders"
            value={state.view}
            onChange={(view) => set({ view })}
            options={[
              { value: 'principal' as View, label: 'principal axes' },
              { value: 'marginal' as View, label: 'σ₁, σ₂, ρ' },
            ]}
          />
          {state.view === 'principal' ? (
            <>
              <NumberField label="sd along axis 1, a" value={a.value} onChange={a.set} {...SD} />
              <NumberField label="sd along axis 2, b" value={b.value} onChange={b.set} {...SD} />
              <NumberField
                label="rotation θ (°)"
                value={theta.value}
                onChange={theta.set}
                min={0}
                max={359}
                integer
                format={(v) => `${Math.round(v)}°`}
              />
            </>
          ) : (
            <>
              <NumberField
                label="σ₁"
                value={sigma1}
                onChange={(v) => setMarginal({ s1: v })}
                min={0.2}
                max={3}
                step={0.05}
              />
              <NumberField
                label="σ₂"
                value={sigma2}
                onChange={(v) => setMarginal({ s2: v })}
                min={0.2}
                max={3}
                step={0.05}
              />
              <NumberField
                label="correlation ρ"
                value={rho}
                onChange={(v) => setMarginal({ r: v })}
                min={-0.95}
                max={0.95}
                step={0.01}
              />
            </>
          )}
        </>
      }
      readouts={[
        { label: 'eigenvalues a², b²', value: `${formatNumber(a2)}, ${formatNumber(b2)}` },
        { label: 'σ₁, σ₂', value: `${formatNumber(sigma1)}, ${formatNumber(sigma2)}` },
        { label: 'ρ', value: formatNumber(rho) },
        { label: 'det Σ = a²b²', value: formatNumber(a2 * b2) },
        { label: 'inside 1σ', value: `${formatNumber(100 * (inside[0] ?? 0))}%` },
        { label: 'inside 2σ', value: `${formatNumber(100 * (inside[1] ?? 0))}%` },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <>
              <DraggablePoints
                points={[mu]}
                labels={['mean']}
                colour={tk.tab2}
                onChange={([p]) => {
                  if (p) set({ mx: centre(p[0]), my: centre(p[1]) })
                }}
              />
              <DraggablePoints
                points={[tip1]}
                labels={['axis 1']}
                colour={tk.tab2}
                onChange={([p]) => {
                  if (!p) return
                  const d: Vec2 = [p[0] - state.mx, p[1] - state.my]
                  set({ a: sd(Math.hypot(...d) / TIP), theta: angle(degrees(Math.atan2(d[1], d[0]))) })
                }}
              />
              <DraggablePoints
                points={[tip2]}
                labels={['axis 2']}
                colour={tk.tab2}
                onChange={([p]) => {
                  if (!p) return
                  const d: Vec2 = [p[0] - state.mx, p[1] - state.my]
                  set({ b: sd(Math.hypot(...d) / TIP), theta: angle(degrees(Math.atan2(d[1], d[0]) - Math.PI / 2)) })
                }}
              />
            </>
          }
        />
      </div>
    </FigureFrame>
  )
}

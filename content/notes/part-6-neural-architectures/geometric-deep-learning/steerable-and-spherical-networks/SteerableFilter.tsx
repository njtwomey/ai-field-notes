import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import {
  basisGrids,
  correlate,
  filterOf,
  orientedPatch,
  type PatchKind,
  steer,
  steeredResponses,
} from '../_shared/steerable'

/** Pixels a side, the width of the radial profiles in pixels, and the highest circular-harmonic order. */
const SIZE = 15
const SIGMA = 2
const ORDERS = 2
const HALF = (SIZE - 1) / 2
const KNOB = 5.5
const DEG = Math.PI / 180
/** Angles at which the filter is rebuilt from scratch and correlated, every 15 degrees. */
const CHECKS = Array.from({ length: 24 }, (_, k) => 15 * k)
const CURVE = Array.from({ length: 361 }, (_, k) => k)

type Preset = 'derivative' | 'line' | 'mixed' | 'random'
const PRESETS: { value: Preset; label: string }[] = [
  { value: 'derivative', label: 'first derivative of a Gaussian (order 1)' },
  { value: 'line', label: 'line detector (orders 0 and 2)' },
  { value: 'mixed', label: 'orders 0 to 2, fixed mix' },
  { value: 'random', label: 'orders 0 to 2, random (seed)' },
]
const PATCHES: { value: PatchKind; label: string }[] = [
  { value: 'edge', label: 'edge' },
  { value: 'bar', label: 'bar' },
  { value: 'corner', label: 'corner' },
]

/** Coefficients in the engine's basis order: order 0, cos 1, sin 1, cos 2, sin 2. */
function coefficients(preset: Preset, seed: number): number[] {
  if (preset === 'derivative') return [0, 1, 0, 0, 0]
  if (preset === 'line') return [-0.6, 0, 0, 1, 0]
  if (preset === 'mixed') return [0.3, 0.8, 0.3, 0.6, -0.4]
  return Array.from(toFlat(new Generator(keyFromPath(0, 'steerable/coefficients', seed)).normal([5])))
}

const wrap360 = (d: number) => ((d % 360) + 360) % 360
const knobAt = (deg: number): [number, number] => [KNOB * Math.cos(deg * DEG), KNOB * Math.sin(deg * DEG)]
const angleOf = (p: readonly [number, number]) => Math.round(wrap360(Math.atan2(p[1], p[0]) / DEG))

/**
 * A filter built from circular harmonics of orders 0 to 2, rotated by changing its coefficients only, and the response
 * of an oriented patch to it at every angle, computed from five basis correlations.
 */
export function SteerableFilter() {
  const { values: state, set } = useParams({
    preset: 'mixed' as Preset,
    patch: 'corner' as PatchKind,
    theta: 30,
    alpha: 60,
    seed: 1,
  })
  const { preset, patch, theta, alpha, seed } = state
  const t = useTokens()

  const basis = useMemo(() => basisGrids(SIZE, ORDERS, SIGMA), [])
  const base = useMemo(() => coefficients(preset, seed), [preset, seed])
  const steered = useMemo(() => steer(base, theta * DEG), [base, theta])
  const filter = useMemo(() => filterOf(steered, basis), [steered, basis])
  const image = useMemo(() => orientedPatch(patch, alpha * DEG, SIZE), [patch, alpha])
  const study = useMemo(() => {
    const resp = basis.map((b) => correlate(image, b.filter))
    const curve = steeredResponses(base, resp, [...CURVE.map((d) => d * DEG), theta * DEG])
    const now = curve.pop() as number
    const rebuilt = CHECKS.map((d) => correlate(image, filterOf(steer(base, d * DEG), basis)))
    const gap = Math.max(...CHECKS.map((d, k) => Math.abs(rebuilt[k] - curve[d])))
    const best = CURVE[curve.indexOf(Math.max(...curve))]
    const magnitudes = [Math.abs(resp[0]), Math.hypot(resp[1], resp[2]), Math.hypot(resp[3], resp[4])]
    return { curve, rebuilt, gap, best, magnitudes, now }
  }, [basis, base, image, theta])

  const diverging = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
    [t.mode],
  )
  const bound = (z: number[][]) => Math.max(1e-9, ...z.flat().map(Math.abs))
  const square = useCallback(
    (title: string, z: number[][], range: number, tip?: [number, number]) => (fig: Figure) =>
      cartesian(
        [
          heatmap(z, {
            x: [-HALF, HALF],
            y: [-HALF, HALF],
            smooth: 'cells',
            ramp: diverging,
            range: [-range, range],
            centre: 0,
            colourBar: false,
            cellText: (v) => formatNumber(v),
          }),
          ...(tip ? [lines([{ name: 'direction', x: [0, tip[0]], y: [0, tip[1]], colour: t.fg }])] : []),
        ],
        {
          figure: fig,
          title,
          aspect: 'equal',
          legend: false,
          x: { show: false, splitLine: false, limits: [-HALF - 0.5, HALF + 0.5] },
          y: { show: false, splitLine: false, limits: [-HALF - 0.5, HALF + 0.5] },
        },
      ),
    [diverging, t],
  )
  const filterBound = useMemo(
    () => Math.max(...CHECKS.map((d) => bound(filterOf(steer(base, d * DEG), basis)))),
    [base, basis],
  )
  const buildFilter = useMemo(
    () => square(`filter turned by ${theta}°`, filter, filterBound, knobAt(theta)),
    [square, theta, filter, filterBound],
  )
  const buildPatch = useMemo(
    () => square(`${patch}, normal at ${alpha}°`, image, 1, knobAt(alpha)),
    [square, patch, alpha, image],
  )
  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'steered from 5 basis responses', x: CURVE, y: study.curve, colour: t.tab0 }]),
          points([{ name: 'filter rebuilt at the angle', x: CHECKS, y: study.rebuilt, colour: t.fg, size: 6 }]),
        ],
        {
          figure: fig,
          title: 'response against filter angle',
          legend: false,
          x: { label: 'filter angle $\\theta$ (degrees)', limits: [0, 360], ticks: { interval: 90 } },
          y: { label: 'response' },
        },
      ),
    [study, t],
  )
  const weights = steered
  const basisBound = Math.max(...basis.map((b) => bound(b.filter)))
  const basisPanels = basis.map((b, k) => ({
    key: `${b.order}-${b.part}`,
    build: square(
      `${b.order === 0 ? 'order 0' : `${b.part} $${b.order}\\varphi$`}: × ${formatNumber(weights[k])}`,
      b.filter,
      basisBound,
    ),
  }))

  const handle = (value: number, key: 'theta' | 'alpha', label: string) => (
    <DraggablePoints
      points={[knobAt(value)]}
      labels={[label]}
      colour={t.tab1}
      constrain={onCircle([0, 0], KNOB)}
      onChange={(pts) => {
        const p = pts[0]
        if (p !== undefined) set(key === 'theta' ? { theta: angleOf(p) } : { alpha: angleOf(p) })
      }}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A steerable filter turns by mixing its coefficients"
      controls={
        <>
          <Select label="filter" value={preset} options={PRESETS} onChange={(v) => set({ preset: v })} />
          <Select label="patch" value={patch} options={PATCHES} onChange={(v) => set({ patch: v })} />
          <NumberField
            label="seed (random filter)"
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
        { label: 'response at $\\theta$', value: formatNumber(study.now) },
        { label: 'best filter angle', value: `${study.best}°` },
        { label: 'max |steered − rebuilt| over 24 angles', value: formatNumber(study.gap) },
        {
          label: 'patch strength per order $|C_m + i S_m|$, $m = 0, 1, 2$',
          value: study.magnitudes.map((v) => formatNumber(v)).join(', '),
        },
      ]}
      caption={`Top left: a ${SIZE} × ${SIZE} filter $f(r, \\varphi) = \\sum_m R_m(r)(a_m \\cos m\\varphi + b_m \\sin m\\varphi)$ with orders $m = 0, 1, 2$ and radial profiles $R_m(r) = (r/${SIGMA})^m \\exp(-r^2/${2 * SIGMA * SIGMA})$, red positive and blue negative. Drag its handle to turn it by $\\theta$: the figure only rotates each pair $(a_m, b_m)$ by the angle $m\\theta$ and resamples nothing. Bottom row: the five basis filters and their current weights; the filter is their weighted sum. Top middle: an oriented test patch; drag its handle to turn it. Top right: the patch's response to the filter at every angle. The line is computed from the patch's five correlations with the basis filters, as a trigonometric polynomial of degree 2 in $\\theta$. The dots rebuild the turned filter from its formula every 15° and correlate it with the patch; they lie on the line to rounding error. The vertical handle also sets $\\theta$. Turning the patch shifts the response curve by the same angle, and the strength of each order stays the same up to the sampling of the pixel grid. An edge has only order 1, a bar only orders 0 and 2.`}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildFilter}
          overlay={handle(theta, 'theta', 'filter angle')}
        />
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildPatch}
          overlay={handle(alpha, 'alpha', 'patch angle')}
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={1}
          build={buildCurve}
          overlay={
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={theta}
              onChange={(v) => set({ theta: Math.round(wrap360(v)) })}
              min={0}
              max={359}
              step={1}
              label={`$\\theta$ = ${theta}°`}
            />
          }
        />
      </div>
      <div className="mt-2 grid grid-cols-5 gap-2">
        {basisPanels.map((p) => (
          <ResponsiveChart key={p.key} className="min-w-0" aspect={1} build={p.build} />
        ))}
      </div>
    </FigureFrame>
  )
}

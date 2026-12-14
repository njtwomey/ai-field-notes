import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import { niceRange, type Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { regulariseCovariance } from 'omai-engine/covariance'
import { ledoitWolf } from 'omai-engine/stats'
import { toArray } from 'omai-engine/tensor'
import {
  eigenvalues,
  gaussianRows,
  sampleCovariance,
  spectralDistance,
  type Matrix,
  type SparsifyRule,
} from '../_shared/covariance'

const P = 30
/** A banded covariance: unit variances, 0.5 at lag 1, 0.25 at lag 2 and zero beyond (eigenvalues 0.26 to 2.49). */
const BANDED: Matrix = Array.from({ length: P }, (_, i) =>
  Array.from({ length: P }, (_, j) => [1, 0.5, 0.25][Math.abs(i - j)] ?? 0),
)
/** The same matrix with the variables in the order 0, 7, 14, …: as sparse, but no longer banded. */
const ORDER = Array.from({ length: P }, (_, i) => (i * 7) % P)
const SHUFFLED: Matrix = ORDER.map((i) => ORDER.map((j) => BANDED[i][j]))

/** A sample covariance thresholded, banded or tapered (engine `regulariseCovariance`), as rows. */
const regularise = (s: Matrix, rule: SparsifyRule, level: number): Matrix =>
  toArray(regulariseCovariance(s, { rule, level })) as Matrix

const TRUTHS = [
  { value: 'banded', label: 'banded (variables in order)' },
  { value: 'shuffled', label: 'sparse, variables shuffled' },
] as const
type Truth = (typeof TRUTHS)[number]['value']
const RULES = [
  { value: 'hard', label: 'hard thresholding' },
  { value: 'soft', label: 'soft thresholding' },
  { value: 'band', label: 'banding' },
  { value: 'taper', label: 'tapering' },
] as const
const THRESHOLDS = Array.from({ length: 41 }, (_, k) => k * 0.02)
const BANDWIDTHS = Array.from({ length: P }, (_, k) => k)
const AXIS = Array.from({ length: P }, (_, k) => k + 1)

/** Rows flipped so that row 1 is drawn at the top, as a matrix is read. */
const flip = (m: Matrix) => [...m].reverse()

/**
 * Thresholding, banding and tapering of a sample covariance: heat maps of the truth, the sample covariance and the
 * estimate, and the spectral-norm error of the estimate for every threshold or bandwidth.
 */
export function ThresholdBand() {
  const t = useTokens()
  const { values, set } = useParams({
    truth: 'banded' as Truth,
    rule: 'hard' as SparsifyRule,
    threshold: 0.24,
    bandwidth: 2,
    n: 50,
    seed: 1,
  })
  const { truth, rule, threshold, bandwidth, n, seed } = values
  const sigma = truth === 'banded' ? BANDED : SHUFFLED
  const byBand = rule === 'band' || rule === 'taper'
  const level = byBand ? bandwidth : threshold

  const sample = useMemo(() => {
    const x = gaussianRows(seed, n, sigma)
    const s = sampleCovariance(x)
    return {
      s,
      error: spectralDistance(s, sigma),
      lw: spectralDistance(toArray(ledoitWolf(x).covariance) as Matrix, sigma),
    }
  }, [seed, n, sigma])
  const grid = byBand ? BANDWIDTHS : THRESHOLDS
  const curve = useMemo(
    () => grid.map((l) => spectralDistance(regularise(sample.s, rule, l), sigma)),
    [grid, sample, rule, sigma],
  )
  const estimate = useMemo(() => regularise(sample.s, rule, level), [sample, rule, level])
  const error = spectralDistance(estimate, sigma)
  const smallest = eigenvalues(estimate)[P - 1]
  const best = curve.indexOf(Math.min(...curve))

  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
    [t.mode],
  )
  const matrixPanel = useCallback(
    // No colour bar: on one panel of three it took most of that panel's width. The caption gives the scale.
    (m: Matrix, title: string) => (fig: Figure) =>
      cartesian([heatmap(flip(m), { x: AXIS, y: AXIS, ramp, centre: 0, range: [-1, 1], colourBar: false })], {
        figure: fig,
        title,
        aspect: 'equal',
        x: { show: false, splitLine: false },
        y: { show: false, splitLine: false },
      }),
    [ramp],
  )
  const buildTruth = useMemo(() => matrixPanel(sigma, 'true $\\Sigma$'), [matrixPanel, sigma])
  const buildSample = useMemo(() => matrixPanel(sample.s, 'sample $S$'), [matrixPanel, sample])
  const buildEstimate = useMemo(() => matrixPanel(estimate, 'estimate'), [matrixPanel, estimate])

  const yMax = niceRange([0, Math.max(sample.error, ...curve) * 1.1])[1]
  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'estimate', x: grid, y: curve, colour: t.tab0, width: 2 },
            {
              name: 'sample $S$',
              x: [grid[0], grid[grid.length - 1]],
              y: [sample.error, sample.error],
              colour: t.muted,
              width: 1.5,
              dash: 'dashed',
            },
            {
              name: 'Ledoit–Wolf',
              x: [grid[0], grid[grid.length - 1]],
              y: [sample.lw, sample.lw],
              colour: t.tab1,
              width: 1.5,
              dash: 'dotted',
            },
          ]),
          points([{ name: 'current', x: [level], y: [error], colour: t.fg, symbol: 'diamond', size: 14 }]),
        ],
        {
          figure: fig,
          x: { label: byBand ? 'bandwidth $k$' : 'threshold $t$', limits: [grid[0], grid[grid.length - 1]] },
          y: { label: '‖Σ̂ − Σ‖₂', limits: [0, yMax] },
        },
      ),
    [grid, curve, sample, level, error, byBand, yMax, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Thresholding and banding a sample covariance"
      caption={`${P} variables with a sparse true covariance: unit variances, 0.5 between neighbours, 0.25 two apart, zero further away. Top: the truth, the sample covariance of $n$ observations and the estimate, on one scale from −1 (dark blue) through 0 (neutral) to 1 (dark red). Bottom: the spectral-norm error of the estimate for every threshold or bandwidth (blue), against the sample covariance (dashed grey) and Ledoit–Wolf shrinkage (dotted orange). Drag the line on the error curve; the ink diamond marks the current estimate. Banding needs the variables in an order where the large entries sit near the diagonal; shuffle them and only thresholding still works. Hard thresholding can leave a matrix with negative eigenvalues.`}
      controls={
        <>
          <Select label="truth" value={truth} options={TRUTHS} onChange={(v) => set({ truth: v })} />
          <Select label="rule" value={rule} options={RULES} onChange={(v) => set({ rule: v })} />
          {byBand ? (
            <NumberField
              label="bandwidth $k$"
              value={bandwidth}
              onChange={(v) => set({ bandwidth: v })}
              min={0}
              max={P - 1}
              step={1}
              integer
            />
          ) : (
            <NumberField
              label="threshold $t$"
              value={threshold}
              onChange={(v) => set({ threshold: v })}
              min={0}
              max={0.8}
              step={0.01}
            />
          )}
          <NumberField
            label="observations $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={1000}
            step={10}
            integer
            ladder={[20, 50, 200]}
          />
          <NumberField
            label="seed"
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
        { label: 'error: sample S', value: formatNumber(sample.error) },
        { label: 'error: Ledoit–Wolf', value: formatNumber(sample.lw) },
        { label: 'error: estimate', value: formatNumber(error) },
        {
          label: `best ${byBand ? 'k' : 't'} on the grid`,
          value: `${formatNumber(grid[best])} (error ${formatNumber(curve[best])})`,
        },
        { label: 'smallest eigenvalue of the estimate', value: formatNumber(smallest) },
      ]}
    >
      <div className="grid grid-cols-3 gap-2">
        <ResponsiveChart className="min-w-0" square build={buildTruth} />
        <ResponsiveChart className="min-w-0" square build={buildSample} />
        <ResponsiveChart className="min-w-0" square build={buildEstimate} />
      </div>
      <ResponsiveChart
        aspect={720 / 260}
        narrowAspect={350 / 260}
        build={buildCurve}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={level}
            min={grid[0]}
            max={grid[grid.length - 1]}
            step={byBand ? 1 : 0.01}
            label={byBand ? '$k$' : '$t$'}
            onChange={(v) => set(byBand ? { bandwidth: Math.round(v) } : { threshold: v })}
          />
        }
      />
    </FigureFrame>
  )
}

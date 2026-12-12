import { useCallback, useEffect, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { tensor } from 'omai-engine/tensor'
import { fitSpiral, POINTS, spiralData, spreadLabels } from './spiral-study'

const RANGE: [number, number] = [-3.5, 3.5]
const NG = 36
const G = Array.from({ length: NG }, (_, j) => RANGE[0] + ((j + 0.5) * (RANGE[1] - RANGE[0])) / NG)
const GRID = tensor(G.flatMap((gy) => G.map((gx) => [gx, gy])))
const SWEEP = [1, 10, 100, 1e3, 1e4, 1e5, 1e6]

/** The value once it has stopped changing for `ms` (the γ_I sweep reruns once the controls settle). */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/**
 * Semi-supervised regression on a spiral: kernel ridge regression on the labelled points against Laplacian
 * regularised least squares on a graph of all points, as the intrinsic weight grows.
 */
export function SpiralRegression() {
  const t = useTokens()
  const { values, set } = useParams({ gammaI: 1e4, gammaA: 1e-3, lengthscale: 0.6, k: 6, labels: 5, seed: 1 })
  const { gammaI, gammaA, lengthscale, k, labels, seed } = values
  const data = useMemo(() => spiralData(seed), [seed])
  const labelled = useMemo(() => spreadLabels(labels), [labels])

  const fits = useMemo(
    () => ({
      ridge: fitSpiral(data, k, labelled, { lengthscale, gammaA, gammaI: 0 }),
      lap: fitSpiral(data, k, labelled, { lengthscale, gammaA, gammaI, extra: GRID }),
    }),
    [data, k, labelled, lengthscale, gammaA, gammaI],
  )
  const sweepInputs = useMemo(
    () => ({ data, k, labelled, lengthscale, gammaA }),
    [data, k, labelled, lengthscale, gammaA],
  )
  const settled = useSettled(sweepInputs)
  const sweep = useMemo(
    () =>
      SWEEP.map(
        (g) =>
          fitSpiral(settled.data, settled.k, settled.labelled, {
            lengthscale: settled.lengthscale,
            gammaA: settled.gammaA,
            gammaI: g,
          }).rmse,
      ),
    [settled],
  )
  const sweepStale = settled !== sweepInputs
  const { ridge, lap } = fits

  const surface = useMemo(
    () =>
      heatmap(
        G.map((_, i) => Array.from(lap.extra.slice(i * NG, (i + 1) * NG))),
        {
          x: G,
          y: G,
          ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
          range: [-1, 1],
          centre: 0,
          label: 'f(x)',
          opacity: 0.6,
        },
      ),
    [lap, t.mode],
  )

  const buildPlane = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          points([
            {
              name: 'points',
              x: data.xy.map((p) => p[0]),
              y: data.xy.map((p) => p[1]),
              colour: t.muted,
              size: 4,
              opacity: 0.7,
            },
            {
              name: 'labelled',
              x: labelled.map((i) => data.xy[i][0]),
              y: labelled.map((i) => data.xy[i][1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'LapRLS over the plane',
          aspect: 'equal',
          x: { label: 'x₁', limits: RANGE },
          y: { label: 'x₂', limits: RANGE },
        },
      ),
    [surface, data, labelled, t],
  )

  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'perfect fit', x: [-1, 1], y: [-1, 1], colour: t.muted, dash: 'dashed', width: 1, opacity: 0.7 },
            { name: 'kernel ridge (γ_I = 0)', x: data.y, y: ridge.fitted, colour: t.tab0 },
            { name: 'LapRLS', x: data.y, y: lap.fitted, colour: t.tab1 },
          ]),
          points([
            {
              name: 'labelled',
              x: labelled.map((i) => data.y[i]),
              y: labelled.map((i) => data.y[i]),
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'predictions along the curve',
          x: { label: 'true position along the spiral', limits: [-1.05, 1.05] },
          y: { label: 'prediction', limits: [-1.6, 1.6] },
        },
      ),
    [data, ridge, lap, labelled, t],
  )

  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'LapRLS', x: SWEEP, y: sweep, colour: t.tab1, markers: true, opacity: sweepStale ? 0.4 : 1 },
            { name: 'kernel ridge', x: [1, 1e6], y: [ridge.rmse, ridge.rmse], colour: t.tab0, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          title: 'error against γ_I',
          x: { label: 'intrinsic weight γ_I', scale: 'log', limits: [1, 1e6] },
          y: { label: 'RMSE on unlabelled points', limits: [0, 0.6] },
        },
      ),
    [sweep, sweepStale, ridge, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Smooth along the curve, not across it"
      caption={`${POINTS} points along a spiral; the target of each is its position along the curve, from −1 at the inner end to 1 at the outer end. A few points spread along the curve are labelled (ink). Left: Laplacian regularised least squares (LapRLS) on a k-nearest-neighbour graph of all points, shaded over the plane, with the points. Middle: predictions at every point against the true position, for kernel ridge regression on the labelled points alone (γ_I = 0) and for LapRLS; the diagonal is a perfect fit. Right: the error on the unlabelled points as the intrinsic weight grows; drag the vertical line to set γ_I. Kernel ridge regression measures distance in the plane, so it shrinks to zero between labels and lets neighbouring arms of the spiral share values. The graph penalty measures change along the curve, so LapRLS interpolates between labels in arc length. Too large a γ_I flattens the fit towards one constant, which fits the labels badly.`}
      controls={
        <>
          <NumberField
            label="ambient weight γ_A"
            value={gammaA}
            onChange={(v) => set({ gammaA: v })}
            min={1e-6}
            max={10}
            log
            ladder={[1e-4, 1e-3, 1e-2]}
            slider={false}
          />
          <NumberField
            label="kernel lengthscale ℓ"
            value={lengthscale}
            onChange={(v) => set({ lengthscale: v })}
            min={0.05}
            max={5}
            step={0.05}
            ladder={[0.3, 0.6, 1.2]}
            slider={false}
          />
          <NumberField
            label="graph neighbours k"
            value={k}
            onChange={(v) => set({ k: v })}
            min={2}
            max={30}
            integer
            ladder={[4, 6, 10]}
            slider={false}
          />
          <NumberField
            label="labelled points"
            value={labels}
            onChange={(v) => set({ labels: v })}
            min={2}
            max={40}
            integer
            ladder={[3, 5, 10, 20]}
            slider={false}
          />
          <NumberField
            label="data seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'RMSE, kernel ridge', value: formatNumber(ridge.rmse) },
        { label: 'RMSE, LapRLS', value: formatNumber(lap.rmse) },
        { label: 'γ_I / n²', value: formatNumber(gammaI / POINTS ** 2) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" square build={buildPlane} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={0.85} build={buildFit} />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={0.85}
          build={buildSweep}
          overlay={
            <DraggableLine
              axis="x"
              value={Math.min(1e6, Math.max(1, gammaI))}
              min={1}
              max={1e6}
              label="γ_I"
              onChange={(v) => set({ gammaI: Number(Math.min(1e6, Math.max(1, v)).toPrecision(2)) })}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linearSelfSupervision, regressionCoefficient, type ViewFeature } from '../_shared/linear-jepa'

/** The shape feature is fixed: nearly all of its variance is shared by the two views. */
const SHAPE: ViewFeature = { name: 'object shape', shared: 1, noise: 0.1 }

/** A time by which both objectives have settled: twenty times the slower objective's leading-order critical time. */
function horizonFor(features: readonly ViewFeature[], depth: number, init: number): number {
  const lambda = Math.min(...features.map((f) => f.shared))
  const jepa = depth / ((2 * depth - 1) * lambda * init ** ((2 * depth - 1) / depth))
  const mae = depth > 1 ? depth / ((depth - 1) * lambda * init ** ((depth - 1) / depth)) : Math.log(1 / init) / lambda
  return Math.min(1e9, 20 * Math.max(jepa, mae))
}

/**
 * Deep linear encoders trained on two views by reconstruction (MAE) or by predicting the target encoder's output
 * (JEPA): the gain each objective gives a predictable low-variance feature and a noisy high-variance one.
 */
export function JepaFeatureBias() {
  const t = useTokens()
  const { values, set } = useParams({ depth: 3, init: 0.01, textureShared: 3, textureNoise: 9 })
  const { depth, init, textureShared, textureNoise } = values
  const features = useMemo<ViewFeature[]>(
    () => [SHAPE, { name: 'pixel texture', shared: textureShared, noise: textureNoise }],
    [textureShared, textureNoise],
  )
  const run = useMemo(
    () => linearSelfSupervision({ features, depth, init, horizon: horizonFor(features, depth, init) }),
    [features, depth, init],
  )
  const times = run.times.slice(1)
  const end = times[times.length - 1] ?? 1
  const rho = features.map(regressionCoefficient)

  const panel = useCallback(
    (paths: number[][], limits: number[], title: string) => (fig: Figure) =>
      cartesian(
        [
          lines(
            limits.map((w) => ({
              name: 'limit',
              x: [times[0] ?? 1e-3, end],
              y: [w, w],
              colour: t.muted,
              dash: 'dashed' as const,
              width: 1,
            })),
          ),
          lines([
            { name: 'object shape', x: times, y: (paths[0] ?? []).slice(1), colour: t.tab0 },
            { name: 'pixel texture', x: times, y: (paths[1] ?? []).slice(1), colour: t.tab1 },
          ]),
        ],
        {
          figure: fig,
          title,
          x: { label: 'training time (gradient flow)', scale: 'log', limits: [times[0] ?? 1e-3, end] },
          y: { label: 'encoder gain on the feature', limits: [0, 1] },
        },
      ),
    [times, end, t],
  )
  const buildMae = useMemo(() => panel(run.mae, run.maeLimit, 'reconstruct the target view (MAE)'), [panel, run])
  const buildJepa = useMemo(() => panel(run.jepa, run.jepaLimit, 'predict its embedding (JEPA)'), [panel, run])

  const share = (limit: number[]) => (limit[1] ?? 0) / ((limit[0] ?? 0) + (limit[1] ?? 0))
  /** The feature whose gain doubles first. */
  const first = (doubling: number[]) => {
    const shape = Number.isNaN(doubling[0] ?? Number.NaN) ? Infinity : (doubling[0] as number)
    const texture = Number.isNaN(doubling[1] ?? Number.NaN) ? Infinity : (doubling[1] as number)
    if (shape === Infinity && texture === Infinity) return 'neither'
    return texture < shape ? 'texture' : 'shape'
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Predicting embeddings ignores what cannot be predicted"
      caption={`Two views of an image share each feature's signal and add their own noise. Object shape has shared variance 1 and noise variance 0.1, so the target view's shape is almost fully predictable from the context view (regression coefficient ρ = ${formatNumber(rho[0] ?? 0)}). Pixel texture has larger variance but is mostly noise (ρ = ${formatNumber(rho[1] ?? 0)}). Each curve is the gain of a depth-L linear encoder on one feature under gradient flow from a small start, on a log time axis; dashed lines are the limits, ρ^(L/(L+1)) for reconstruction and ρ^L for embedding prediction. Reconstruction grows the high-variance texture first and keeps a large gain on it. Embedding prediction keeps the texture gain near zero and spends the encoder on shape, more so the deeper the encoder; from depth 3 its shape gain also doubles before the texture gain. Change the texture's noise to move its ρ, and the depth to see the order change.`}
      controls={
        <>
          <NumberField
            label="encoder depth L"
            value={depth}
            onChange={(v) => set({ depth: v })}
            min={1}
            max={6}
            integer
            ladder={[1, 2, 3, 4]}
            slider={false}
          />
          <NumberField
            label="initial gain ε"
            value={init}
            onChange={(v) => set({ init: v })}
            min={0.001}
            max={0.2}
            log
            ladder={[0.003, 0.01, 0.03]}
            slider={false}
          />
          <NumberField
            label="texture shared variance"
            value={textureShared}
            onChange={(v) => set({ textureShared: v })}
            min={0.1}
            max={10}
            step={0.1}
          />
          <NumberField
            label="texture noise variance"
            value={textureNoise}
            onChange={(v) => set({ textureNoise: v })}
            min={0}
            max={30}
            step={0.5}
          />
        </>
      }
      readouts={[
        { label: 'texture ρ', value: formatNumber(rho[1] ?? 0) },
        { label: 'texture share of the gain, MAE', value: formatNumber(share(run.maeLimit)) },
        { label: 'texture share of the gain, JEPA', value: formatNumber(share(run.jepaLimit)) },
        { label: 'doubles first, MAE', value: first(run.maeDoublingTime) },
        { label: 'doubles first, JEPA', value: first(run.jepaDoublingTime) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={480 / 320} narrowAspect={360 / 300} build={buildMae} />
        <ResponsiveChart className="min-w-0" aspect={480 / 320} narrowAspect={360 / 300} build={buildJepa} />
      </div>
    </FigureFrame>
  )
}

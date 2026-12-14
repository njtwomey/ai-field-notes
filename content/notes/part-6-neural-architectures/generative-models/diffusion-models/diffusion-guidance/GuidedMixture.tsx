import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  CLASS_MEANS,
  CLASS_NAMES,
  cloudSummary,
  guidedRun,
  mixtureData,
  type Thresholding,
} from '../_shared/guided-sampling'

const SAMPLES = 300
const SWEEP = Array.from({ length: 13 }, (_, i) => i)
const STEPS = 40
const DATA = mixtureData(450, 0)
const THRESHOLDS: { value: Thresholding; label: string }[] = [
  { value: 'none', label: 'none' },
  { value: 'static', label: 'static: clip $\\hat{x}_0$ to $[-1, 1]$' },
  { value: 'dynamic', label: 'dynamic: rescale $\\hat{x}_0$ by its largest |value|' },
]
const CLASSES = CLASS_NAMES.map((name, k) => ({ value: String(k), label: name }))
const BOX = { x: [-1, 1, 1, -1, -1], y: [-1, -1, 1, 1, -1] }
const pct = (v: number) => `${Math.round(100 * v)}%`
const f2 = (v: number) => formatNumber(Number(v.toFixed(2)))

/**
 * Classifier-free guidance on a planted mixture of three overlapping classes in the data range [−1, 1]². Each class
 * is one Gaussian component, so the conditional and unconditional noise predictions are exact. DDIM (40 steps) draws
 * 300 samples of one class with guidance weight w, optionally keeping the clean-data estimate in range at every step.
 */
export function GuidedMixture() {
  const t = useTokens()
  const { values, set } = useParams({ w: 3, threshold: 'none' as Thresholding, target: '1' })
  const target = Number(values.target)

  const run = useMemo(
    () => guidedRun(target, values.w, values.threshold, { n: SAMPLES, steps: STEPS, seed: 0 }),
    [target, values.w, values.threshold],
  )
  const summary = useMemo(() => cloudSummary(run.samples), [run])
  // The trade-off curve: 150 unthresholded samples at each whole w from 0 to 12.
  const sweep = useMemo(
    () => SWEEP.map((w) => cloudSummary(guidedRun(target, w, 'none', { n: 150, steps: STEPS, seed: 1 }).samples)),
    [target],
  )
  const plain = sweep[0] ?? summary

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'data, all classes',
              x: DATA.x.map((p) => p[0] ?? 0),
              y: DATA.x.map((p) => p[1] ?? 0),
              colour: t.muted,
              size: 3,
              opacity: 0.6,
            },
          ]),
          lines([{ name: 'data range', x: BOX.x, y: BOX.y, colour: t.fg, dash: 'dashed', width: 1 }]),
          points([
            {
              name: `guided samples of class ${CLASS_NAMES[target] ?? ''}`,
              x: run.samples.map((p) => p[0] ?? 0),
              y: run.samples.map((p) => p[1] ?? 0),
              colour: t.tab0,
              size: 4,
            },
            {
              name: 'class means',
              x: CLASS_MEANS.map((m) => m[0]),
              y: CLASS_MEANS.map((m) => m[1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-1.8, 1.8] },
          y: { label: '$x_2$', limits: [-1.8, 1.8] },
        },
      ),
    [run, target, t],
  )
  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'spread (sd per axis)', x: SWEEP, y: sweep.map((s) => s.spread), colour: t.tab0, markers: true },
            {
              name: 'share outside $[-1, 1]^2$',
              x: SWEEP,
              y: sweep.map((s) => s.outside),
              colour: t.tab1,
              markers: true,
            },
          ]),
          points([
            {
              name: 'current $w$',
              x: [values.w, values.w],
              y: [summary.spread, summary.outside],
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'guidance weight $w$', limits: [0, 12] },
          y: { label: 'spread / share', limits: [0, 1] },
        },
      ),
    [sweep, summary, values.w, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Guidance on a two-dimensional mixture: sharper classes, then samples out of range"
      caption="Three equally likely classes, $\mathcal{N}(\mu_k, 0.3^2 I)$, overlap inside the data range $[-1, 1]^2$ (dashed square; grey: data). The blue points are 300 DDIM samples of one class under classifier-free guidance with weight $w$, using the exact conditional and unconditional noise predictions of the mixture. As $w$ grows the samples leave the region the other classes share, tighten and move outwards; from $w \approx 2$ a growing share lands outside the data range, and by $w = 6$ most samples do: the two-dimensional picture of oversaturated pixels. Static thresholding clips the clean-data estimate $\hat{x}_0$ to the range at every step; dynamic thresholding divides $\hat{x}_0$ by its largest absolute coordinate when that exceeds 1, which keeps the direction of each estimate. Both keep every sample in range. Right: the spread of the unthresholded samples (blue) and the share outside the range (orange) against $w$ (150 samples per point); the diamonds mark the current setting."
      controls={
        <>
          <NumberField
            label="guidance weight $w$"
            value={values.w}
            onChange={(v) => set({ w: v })}
            min={0}
            max={12}
            step={0.5}
          />
          <Select
            label="thresholding"
            value={values.threshold}
            options={THRESHOLDS}
            onChange={(v) => set({ threshold: v })}
          />
          <Select label="class" value={values.target} options={CLASSES} onChange={(v) => set({ target: v })} />
        </>
      }
      readouts={[
        { label: 'outside the data range', value: pct(summary.outside) },
        { label: 'on its boundary', value: pct(summary.boundary) },
        { label: 'sample mean', value: `(${f2(summary.mean[0])}, ${f2(summary.mean[1])})` },
        { label: 'spread (sd per axis), $w = 0$ → now', value: `${f2(plain.spread)} → ${f2(summary.spread)}` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1} build={build} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildSweep} />
      </div>
    </FigureFrame>
  )
}

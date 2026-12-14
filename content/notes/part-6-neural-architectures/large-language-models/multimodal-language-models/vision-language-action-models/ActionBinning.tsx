import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { actionBins, sampleActions } from '../_shared/multimodal-tokens'

const N = 1000
const GRID_POINTS = 2001
const f3 = (v: number) => formatNumber(Number(v.toFixed(3)))

/**
 * Discretising one action dimension into equal-width bins, with bounds at the sample's minimum and maximum or at its
 * 1st and 99th percentiles, and the quantisation error each choice leaves.
 */
export function ActionBinning() {
  const t = useTokens()
  const { values, set } = useParams({ bins: 256, outliers: 0.02, seed: 3, action: 2.5 })
  const sample = useMemo(() => sampleActions(values.seed, N, values.outliers), [values.seed, values.outliers])
  const minmax = useMemo(() => actionBins(sample, values.bins, 'minmax'), [sample, values.bins])
  const quant = useMemo(() => actionBins(sample, values.bins, 'quantile'), [sample, values.bins])
  const grid = useMemo(
    () => Array.from({ length: GRID_POINTS }, (_, i) => minmax.lo + ((minmax.hi - minmax.lo) * i) / (GRID_POINTS - 1)),
    [minmax],
  )
  const errors = useMemo(() => {
    const err = (b: typeof minmax) => {
      const back = b.decode(b.encode(grid))
      return grid.map((x, i) => (back[i] ?? x) - x)
    }
    return { minmax: err(minmax), quant: err(quant) }
  }, [grid, minmax, quant])
  const stats = useMemo(() => {
    const inside = sample.filter((v) => v >= quant.lo && v <= quant.hi)
    const rms = (b: typeof minmax, xs: number[]) => {
      const back = b.decode(b.encode(xs))
      return Math.sqrt(xs.reduce((s, x, i) => s + ((back[i] ?? x) - x) ** 2, 0) / Math.max(1, xs.length))
    }
    const backAll = quant.decode(quant.encode(sample))
    const worst = Math.max(...sample.map((x, i) => Math.abs((backAll[i] ?? x) - x)))
    return { inMinmax: rms(minmax, inside), inQuant: rms(quant, inside), worst, clipped: N - inside.length }
  }, [sample, minmax, quant])
  const action = Math.min(minmax.hi, Math.max(minmax.lo, values.action))
  const pick = useMemo(() => {
    const one = (b: typeof minmax) => {
      const code = b.encode([action])[0] ?? 0
      return { code, value: b.decode([code])[0] ?? 0 }
    }
    return { minmax: one(minmax), quant: one(quant) }
  }, [action, minmax, quant])

  const buildSample = useCallback(
    (fig: Figure) => {
      const top = N / 8
      return cartesian(
        [
          histogram(sample, { bins: 80, colour: t.muted, name: 'sample of actions' }),
          lines([
            { name: 'minimum and maximum', x: [minmax.lo, minmax.lo], y: [0, top], colour: t.tab0 },
            { x: [minmax.hi, minmax.hi], y: [0, top], colour: t.tab0 },
            { name: '1st and 99th percentiles', x: [quant.lo, quant.lo], y: [0, top], colour: t.tab1, dash: 'dashed' },
            { x: [quant.hi, quant.hi], y: [0, top], colour: t.tab1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'displacement per step (mm)', limits: [minmax.lo, minmax.hi] },
          y: { label: 'count', limits: [0, top] },
        },
      )
    },
    [sample, minmax, quant, t],
  )

  const buildError = useCallback(
    (fig: Figure) => {
      const lim = Math.max(minmax.width, quant.width) * 1.5
      return cartesian(
        [
          lines([
            { name: 'bounds at minimum and maximum', x: grid, y: errors.minmax, colour: t.tab0 },
            { name: 'bounds at percentiles', x: grid, y: errors.quant, colour: t.tab1 },
          ]),
          points([
            {
              name: 'this action',
              x: [action, action],
              y: [pick.minmax.value - action, pick.quant.value - action],
              colour: t.fg,
              symbol: 'diamond',
              size: 8,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'action value (mm)', limits: [minmax.lo, minmax.hi] },
          y: { label: 'decoded minus true (mm)', limits: [-lim, lim] },
        },
      )
    },
    [grid, errors, minmax, quant, action, pick, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Turning a continuous action into tokens"
      caption="A seeded sample of 1000 values of one action dimension, an end-effector displacement in millimetres per step: mostly a normal spread with standard deviation 4 mm, plus a small share of recovery motions six times larger. Each value becomes one of $B$ tokens: the bin it falls in, with $B$ equal-width bins between two bounds, and a token decodes to its bin's centre. With bounds at the minimum and maximum (RT-2; solid blue lines on the left), a few outliers stretch every bin. With bounds at the 1st and 99th percentiles (OpenVLA; dashed orange lines), the bins are several times narrower for typical actions, and values beyond the bounds are clipped to the edge bins. Right: the error left after encoding and decoding, a sawtooth of half a bin width inside the bounds that grows without limit outside them. Drag the vertical line to choose an action and read its tokens."
      controls={
        <>
          <NumberField
            label="bins $B$"
            value={values.bins}
            onChange={(v) => set({ bins: v })}
            min={4}
            max={1024}
            step={1}
            integer
            ladder={[16, 64, 256]}
          />
          <NumberField
            label="share of outliers"
            value={values.outliers}
            onChange={(v) => set({ outliers: v })}
            min={0}
            max={0.1}
            step={0.005}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'bin width: min–max / percentiles (mm)', value: `${f3(minmax.width)} / ${f3(quant.width)}` },
        {
          label: 'RMS error inside the percentiles (mm)',
          value: `${f3(stats.inMinmax)} / ${f3(stats.inQuant)}`,
        },
        {
          label: 'values clipped by percentile bounds',
          value: `${stats.clipped} of ${N}, worst error ${f3(stats.worst)} mm`,
        },
        {
          label: 'this action: tokens',
          value: `${pick.minmax.code} → ${f3(pick.minmax.value)} mm / ${pick.quant.code} → ${f3(pick.quant.value)} mm`,
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.25} build={buildSample} />
        <ResponsiveChart
          aspect={1.25}
          build={buildError}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={action}
              onChange={(v) => set({ action: Number(v.toFixed(2)) })}
              min={minmax.lo}
              max={minmax.hi}
              step={0.01}
              label="action"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

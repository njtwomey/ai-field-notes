import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { fitRange, plotAspect, useHeldRange } from '../../../_shared/figure-helpers'
import type { PtqInput, PtqStudy } from '../_shared/ptq-study'

const BITS = [2, 3, 4, 5, 6, 7, 8]
const fmt = (v: number | undefined) => (v === undefined || !Number.isFinite(v) ? '—' : formatNumber(v))

export function PtqComparison() {
  const t = useTokens()
  const { values, set } = useParams({ salientScale: 10, samples: 256, seed: 0, bits: 4 })
  const input = useMemo(
    (): PtqInput => ({
      out: 32,
      in: 128,
      samples: values.samples,
      salient: 4,
      salientScale: values.salientScale,
      bits: BITS,
      seed: values.seed,
    }),
    [values.samples, values.salientScale, values.seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, PtqStudy>({
        name: 'quantising the layer',
        module: 'inference/_shared/ptq-study',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<PtqStudy>({ stages, inputs: [input] })
  const [last, setLast] = useState<PtqStudy | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const result = finished ?? last

  const methods = useMemo(
    () => [
      { name: 'round to nearest', y: result?.rtn ?? [], colour: t.tab0 },
      { name: 'GPTQ', y: result?.gptq ?? [], colour: t.tab1 },
      { name: 'AWQ', y: result?.awq ?? [], colour: t.tab2 },
    ],
    [result, t],
  )
  const at = BITS.indexOf(values.bits)
  const range = useHeldRange(
    fitRange(methods.flatMap((m) => m.y).filter(Number.isFinite), { zero: true }),
    `${values.salientScale}-${values.samples}-${values.seed}`,
  )

  const build = useCallback(
    (fig: Figure) => {
      const x = result ? BITS : []
      const picked = result && at >= 0 ? methods.map((m) => m.y[at] ?? 0) : []
      return cartesian(
        [
          lines(methods.map((m) => ({ name: m.name, x, y: m.y, colour: m.colour, width: 2 }))),
          points(methods.map((m) => ({ name: m.name, x, y: m.y, colour: m.colour, size: 6 }))),
          ...(picked.length > 0
            ? [
                points([
                  {
                    name: `b = ${values.bits}`,
                    x: picked.map(() => values.bits),
                    y: picked,
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 10,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'bits b', limits: [1.5, 8.5], ticks: { interval: 1 } },
          y: { label: 'output SNR on held-out inputs (dB)', limits: range },
        },
      )
    },
    [result, methods, at, values.bits, range, t],
  )

  const status =
    job.phase === 'running'
      ? `quantising… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `failed: ${String(job.error)}`
        : 'done'
  const gain = (y: number[] | undefined) => (result && at >= 0 && y ? (y[at] ?? NaN) - (result.rtn[at] ?? NaN) : NaN)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Round to nearest, GPTQ and AWQ on one linear layer"
      purpose="Compare how far each post-training method keeps a quantised layer's output from the original, bit width by bit width."
      caption="A 32 × 128 linear layer is quantised on a per-row grid by round to nearest, GPTQ and AWQ, each fitted on the calibration inputs and scored on 256-sample held-out inputs from the same distribution. The inputs share 8 latent factors, so their channels are correlated, and the first 4 of the 128 input channels carry activations scaled by the salient-channel factor. GPTQ uses the correlations through the Hessian of the output error; AWQ gains only when a few channels have large activations. Every extra bit adds about 6 dB for all three methods."
      controls={
        <>
          <NumberField
            label="salient-channel activation scale"
            value={values.salientScale}
            onChange={(v) => set({ salientScale: v })}
            min={1}
            max={50}
            step={1}
            ladder={[1, 3, 10, 30]}
          />
          <NumberField
            label="calibration samples"
            value={values.samples}
            onChange={(v) => set({ samples: v })}
            min={32}
            max={2048}
            step={32}
            integer
            ladder={[64, 128, 256, 1024]}
          />
          <NumberField
            label="bits b"
            value={values.bits}
            onChange={(v) => set({ bits: v })}
            min={2}
            max={8}
            step={1}
            integer
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={20}
            step={1}
            integer
            ladder={[0, 1, 2]}
          />
        </>
      }
      readouts={[
        { label: 'status', value: status },
        { label: 'round to nearest', value: `${fmt(result?.rtn[at])} dB` },
        { label: 'GPTQ gain', value: `${fmt(gain(result?.gptq))} dB` },
        { label: 'AWQ gain', value: `${fmt(gain(result?.awq))} dB` },
        { label: 'AWQ exponent α', value: fmt(result?.alpha[at]) },
      ]}
    >
      <ResponsiveChart aspect={plotAspect(280)} narrowAspect={1.6} build={build} />
    </FigureFrame>
  )
}

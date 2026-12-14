import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  attentionLayers,
  breakEven,
  fullScores,
  type PerceiverShape,
  perceiverScores,
  selfScores,
} from '../_shared/latent-attention-cost'

// The x axis is log10 of the input length, from 100 to 10 million elements.
const LO = 2
const HI = 7
const LOG_N = Array.from({ length: 201 }, (_, i) => LO + (i * (HI - LO)) / 200)
const SUPERSCRIPT = '⁰¹²³⁴⁵⁶⁷⁸⁹'

/** A count as mantissa × 10 to a power, with the power in superscript digits. */
function sci(v: number): string {
  if (!Number.isFinite(v) || v <= 0) return '0'
  const e = Math.floor(Math.log10(v))
  if (e < 4) return formatNumber(v, { digits: 3 })
  const m = v / 10 ** e
  const power = [...String(e)].map((d) => SUPERSCRIPT[Number(d)] ?? d).join('')
  return `${m.toFixed(2)} × 10${power}`
}

const lengthLabel = (v: number) => {
  const n = 10 ** v
  return n >= 1e6 ? `${formatNumber(n / 1e6)}M` : n >= 1e3 ? `${formatNumber(n / 1e3)}k` : formatNumber(n)
}

/** Attention scores of a Perceiver against full self-attention as the input grows. */
export function LatentCost() {
  const t = useTokens()
  const { values, set } = useParams({
    latents: 512,
    crossAttends: 8,
    latentLayers: 6,
    logN: Math.log10(50176),
  })
  const shape: PerceiverShape = useMemo(
    () => ({
      latents: Math.max(1, Math.round(values.latents)),
      crossAttends: Math.max(1, Math.round(values.crossAttends)),
      latentLayers: Math.max(0, Math.round(values.latentLayers)),
    }),
    [values.latents, values.crossAttends, values.latentLayers],
  )
  const n = Math.round(10 ** values.logN)
  const curves = useMemo(() => {
    const at = LOG_N.map((ln) => perceiverScores(shape, 10 ** ln))
    return {
      full: LOG_N.map((ln) => fullScores(shape, 10 ** ln)),
      cross: at.map((p) => p.cross),
      latent: at.map((p) => p.latent),
      total: at.map((p) => p.total),
    }
  }, [shape])
  const even = breakEven(shape)
  const here = perceiverScores(shape, n)
  const full = fullScores(shape, n)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: `full self-attention, ${attentionLayers(shape)} layers: $L n^2$`,
              x: LOG_N,
              y: curves.full,
              colour: t.tab0,
            },
            { name: 'Perceiver in all', x: LOG_N, y: curves.total, colour: t.tab1, width: 2.5 },
            { name: 'its cross-attends: $R M n$', x: LOG_N, y: curves.cross, colour: t.tab1, dash: 'dashed' },
            { name: 'its latent layers: $R S M^2$', x: LOG_N, y: curves.latent, colour: t.tab2, dash: 'dotted' },
          ]),
          ...(Math.log10(even) >= LO && Math.log10(even) <= HI
            ? [
                points([
                  {
                    name: 'equal cost',
                    x: [Math.log10(even)],
                    y: [fullScores(shape, even)],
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
          x: { label: 'input elements $n$', limits: [LO, HI], ticks: { interval: 1 }, format: lengthLabel },
          y: { label: 'attention scores per example (all layers, one head)', scale: 'log' },
        },
      ),
    [curves, even, shape, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Attention scores of a Perceiver against full self-attention"
      purpose="Set the number of latents and the depth of a Perceiver and drag the input length to compare its attention cost with a transformer of the same depth over the raw input."
      caption={`Number of query-key scores computed for one example by one head in every attention layer, on log scales. A transformer with $L = R(1 + S)$ = ${attentionLayers(shape)} self-attention layers over all $n$ inputs computes $L n^2$ scores. The Perceiver computes $R M n$ in its $R$ cross-attends from $M$ latents to the input (dashed) and $R S M^2$ in its latent self-attention layers (dotted), which do not depend on $n$. Its total grows linearly in $n$, so on long inputs it is cheaper by a factor that grows like $n/M$. The two totals meet at the diamond, $n = M$ = ${formatNumber(Math.round(even))}: on a shorter input full attention is cheaper, because there are more latents than inputs. The defaults are the ImageNet Perceiver: 512 latents, 8 cross-attends with 6 latent layers each, and a $224 \\times 224$ image read as 50,176 pixels. Drag the vertical line to change $n$.`}
      controls={
        <>
          <NumberField
            label="latents $M$"
            value={values.latents}
            onChange={(v) => set({ latents: v })}
            min={1}
            max={8192}
            step={1}
            integer
            ladder={[64, 128, 256, 512, 1024]}
          />
          <NumberField
            label="cross-attends $R$"
            value={values.crossAttends}
            onChange={(v) => set({ crossAttends: v })}
            min={1}
            max={64}
            step={1}
            integer
            ladder={[1, 2, 4, 8]}
          />
          <NumberField
            label="latent layers per cross-attend $S$"
            value={values.latentLayers}
            onChange={(v) => set({ latentLayers: v })}
            min={0}
            max={64}
            step={1}
            integer
            ladder={[1, 2, 6, 12]}
          />
          <NumberField
            label="input elements $n$"
            value={n}
            onChange={(v) => set({ logN: Math.min(HI, Math.max(LO, Math.log10(Math.max(1, v)))) })}
            min={100}
            max={10_000_000}
            step={1}
            integer
            log
            ladder={[196, 2048, 50176, 262144]}
          />
        </>
      }
      readouts={[
        { label: 'input elements $n$', value: formatNumber(n) },
        { label: 'full self-attention, all layers', value: sci(full) },
        { label: 'Perceiver, all layers', value: sci(here.total) },
        { label: 'ratio', value: `${formatNumber(full / here.total, { digits: 3 })} ×` },
        {
          label: 'one full score matrix in bf16',
          value: `${formatNumber((2 * selfScores(n)) / 1e6, { digits: 3 })} MB`,
        },
        {
          label: 'one cross-attention matrix in bf16',
          value: `${formatNumber((2 * shape.latents * n) / 1e6, { digits: 3 })} MB`,
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={values.logN}
            onChange={(v) => set({ logN: Math.min(HI, Math.max(LO, v)) })}
            min={LO}
            max={HI}
            step={0.01}
            label="input length $n$"
            colour={t.tab3}
          />
        }
      />
    </FigureFrame>
  )
}

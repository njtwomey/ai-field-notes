import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  forwardFlops,
  parameterCounts,
  type TransformerShape,
} from '../../training-and-analysis/_shared/transformer-cost'

const MAX_DEPTH = 48
const DEPTHS = Array.from({ length: MAX_DEPTH }, (_, i) => i + 1)
const VOCABULARY = 32000

/** Block parameters of a stack of `layers` blocks of width `width` (64-wide heads, plain feed-forward of width 4d). */
function shapeOf(width: number, layers: number): TransformerShape {
  const heads = Math.max(1, Math.round(width / 64))
  return { width, layers, heads, kvHeads: heads, ffnWidth: 4 * width, gated: false, vocabulary: VOCABULARY, tied: true }
}

/** Parameters and FLOPs per token against depth, for untied blocks and for one block applied T times. */
export function TiedDepth() {
  const t = useTokens()
  const { values, set } = useParams({ width: 512, depth: 12, context: 512 })
  const width = Math.max(64, Math.round(values.width / 64) * 64)
  const depth = Math.min(MAX_DEPTH, Math.max(1, Math.round(values.depth)))
  const one = parameterCounts(shapeOf(width, 1))
  const block = one.nonEmbedding
  const embedding = one.embedding
  const curves = useMemo(
    () => ({
      untied: DEPTHS.map((d) => parameterCounts(shapeOf(width, d)).nonEmbedding / 1e6),
      tiedLine: DEPTHS.map(() => block / 1e6),
    }),
    [width, block],
  )
  // Forward FLOPs per token of the blocks, attending to `context` keys: the same for both, since the work per step is.
  const flopsAt = (d: number) => {
    const f = forwardFlops(shapeOf(width, d), values.context)
    return f.total - f.head
  }
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'untied: $T$ different blocks', x: DEPTHS, y: curves.untied, colour: t.tab0, width: 2.5 },
            { name: 'looped: one block applied $T$ times', x: DEPTHS, y: curves.tiedLine, colour: t.tab1, width: 2.5 },
          ]),
          points([
            {
              name: 'at the chosen depth',
              x: [depth, depth],
              y: [curves.untied[depth - 1] ?? 0, block / 1e6],
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'depth $T$ (blocks applied per token)', limits: [1, MAX_DEPTH] },
          y: { label: 'block parameters (millions)', limits: [0, 1.05 * Math.max(...curves.untied)] },
        },
      ),
    [curves, depth, block, t],
  )
  const flops = flopsAt(depth)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Depth without parameters"
      purpose="Change the width and drag the depth to compare an untied stack with one block looped to the same depth."
      caption={`Parameters of the blocks (attention, feed-forward and normalisation; the embedding of ${formatNumber(VOCABULARY)} tokens is the same for both and left out) against the number of blocks a token passes through. Each block has width $d$, heads of width 64 and a plain feed-forward layer of width $4d$, about $12d^2$ parameters. An untied stack holds $T$ different blocks, so its parameters grow linearly with depth. A looped model applies one block $T$ times, so its parameters stay at one block's. The arithmetic per token is the same for both, ${formatNumber(flops / 1e6, { digits: 3 })} MFLOPs in the forward pass at depth ${depth} with ${formatNumber(values.context)} keys, because every step does the same matrix products. Looping buys depth with compute, not with memory for weights. Drag the vertical line to change the depth.`}
      controls={
        <>
          <NumberField
            label="width $d$"
            value={values.width}
            onChange={(v) => set({ width: v })}
            min={64}
            max={8192}
            step={64}
            integer
            ladder={[256, 512, 1024, 4096]}
          />
          <NumberField
            label="depth $T$"
            value={depth}
            onChange={(v) => set({ depth: v })}
            min={1}
            max={MAX_DEPTH}
            step={1}
            integer
            ladder={[6, 12, 24, 48]}
          />
          <NumberField
            label="keys attended per token"
            value={values.context}
            onChange={(v) => set({ context: Math.max(1, Math.round(v)) })}
            min={1}
            max={131072}
            step={1}
            integer
            log
            ladder={[128, 512, 2048, 8192]}
          />
        </>
      }
      readouts={[
        { label: 'one block', value: `${formatNumber(block / 1e6, { digits: 3 })} M parameters` },
        { label: `untied, T = ${depth}`, value: `${formatNumber(curves.untied[depth - 1] ?? 0, { digits: 3 })} M` },
        { label: `looped, T = ${depth}`, value: `${formatNumber(block / 1e6, { digits: 3 })} M` },
        { label: 'embedding (both)', value: `${formatNumber(embedding / 1e6, { digits: 3 })} M` },
        { label: 'forward FLOPs per token (both)', value: `${formatNumber(flops / 1e6, { digits: 3 })} M` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 260}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={depth}
            onChange={(v) => set({ depth: Math.min(MAX_DEPTH, Math.max(1, Math.round(v))) })}
            min={1}
            max={MAX_DEPTH}
            step={1}
            label="depth $T$"
            colour={t.tab2}
          />
        }
      />
    </FigureFrame>
  )
}

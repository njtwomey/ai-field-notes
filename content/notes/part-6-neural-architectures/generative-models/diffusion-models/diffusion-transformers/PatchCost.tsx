import { useCallback, useMemo } from 'react'
import { cartesian, histogram } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { DIT_SIZES, patchTokens, transformerMultiplyAdds, transformerParameters } from '../_shared/token-costs'

const PATCHES = [1, 2, 4, 8]
const SIZES = DIT_SIZES.map((s) => ({ value: s.name, label: `${s.name} (d = ${s.width}, ${s.depth} blocks)` }))
const g1 = (v: number) => formatNumber(Number((v / 1e9).toFixed(1)))
const m0 = (v: number) => `${Math.round(v / 1e6)} M`

/**
 * Tokens and multiply-adds of one diffusion-transformer forward pass against the patch size p, for an h × w latent.
 * Bars split the cost into the token-wise layers (projections and feed-forward, 12 N d² per block) and the attention
 * itself (2 N² d per block).
 */
export function PatchCost() {
  const t = useTokens()
  const { values, set } = useParams({ side: 32, size: 'DiT-XL' })
  const shape = DIT_SIZES.find((s) => s.name === values.size) ??
    DIT_SIZES[3] ?? { name: 'DiT-XL', width: 1152, depth: 28 }

  const rows = useMemo(
    () =>
      PATCHES.map((p) => {
        const tokens = patchTokens(values.side, values.side, p)
        return { p, tokens, ...transformerMultiplyAdds(shape, tokens) }
      }),
    [values.side, shape],
  )
  const params = transformerParameters(shape)

  const build = useCallback(
    (fig: Figure) => {
      const xs = rows.map((_, i) => i)
      return cartesian(
        [
          histogram(
            xs.map((k) => k - 0.2),
            {
              bins: xs.flatMap((k) => [k - 0.4, k]),
              weights: rows.map((r) => r.linear / 1e9),
              name: 'token-wise layers',
              colour: t.tab0,
            },
          ),
          histogram(
            xs.map((k) => k + 0.2),
            {
              bins: xs.flatMap((k) => [k, k + 0.4]),
              weights: rows.map((r) => r.attention / 1e9),
              name: 'attention scores and mixing',
              colour: t.tab1,
            },
          ),
        ],
        {
          figure: fig,
          x: {
            label: 'patch size $p$ (tokens $N = (h/p)^2$)',
            limits: [-0.6, PATCHES.length - 0.4],
            format: (v: number) => {
              const r = rows[Math.round(v)]
              return Math.abs(v - Math.round(v)) < 1e-6 && r ? `p = ${r.p}, N = ${r.tokens}` : ''
            },
            ticks: { interval: 1 },
          },
          y: { label: '$10^9$ multiply-adds per forward pass' },
        },
      )
    },
    [rows, t],
  )

  const two = rows[1]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What the patch size costs a diffusion transformer"
      caption="An $h \times h \times 4$ latent cut into $p \times p$ patches gives $N = (h/p)^2$ tokens. Each block costs $12 N d^2$ multiply-adds in its projections and feed-forward layer (ratio 4) and $2 N^2 d$ in the attention itself. Halving $p$ multiplies $N$ by 4 and the cost by about 4, more when attention dominates. For DiT-XL on a $32 \times 32$ latent this count gives $118 \times 10^9$ multiply-adds at $p = 2$; Peebles and Xie report 118.6 Gflops for DiT-XL/2, counting a multiply-add as one operation and including the embeddings and adaLN layers. Each bar pair is one patch size: token-wise layers in blue, attention in orange."
      controls={
        <>
          <NumberField
            label="latent side $h$ (image side / 8)"
            value={values.side}
            onChange={(v) => set({ side: v })}
            min={8}
            max={256}
            step={8}
            integer
          />
          <Select label="model" value={values.size} options={SIZES} onChange={(v) => set({ size: v })} />
        </>
      }
      readouts={[
        { label: 'tokens at $p = 2$', value: String(two?.tokens ?? 0) },
        { label: '$10^9$ multiply-adds at $p = 2$', value: g1((two?.linear ?? 0) + (two?.attention ?? 0)) },
        {
          label: 'attention share at $p = 2$',
          value: `${Math.round((100 * (two?.attention ?? 0)) / Math.max((two?.linear ?? 0) + (two?.attention ?? 0), 1))}%`,
        },
        { label: 'block parameters / adaLN regressors', value: `${m0(params.blocks)} / ${m0(params.adaLN)}` },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const SIDES: { value: 256 | 512 | 1024; label: string }[] = [
  { value: 256, label: '256' },
  { value: 512, label: '512' },
  { value: 1024, label: '1024' },
]
const FACTORS: { value: 4 | 8 | 16 | 32; label: string }[] = [
  { value: 4, label: '4' },
  { value: 8, label: '8' },
  { value: 16, label: '16' },
  { value: 32, label: '32' },
]
const LOG_F = [2, 3, 4, 5]

/**
 * The sequence an image becomes: (s / f)² tokens for an s × s image and a tokeniser that shrinks each side by f, each
 * token log2 K bits for a codebook of $K$ entries, and (s / f)⁴ query-key pairs per attention layer over the sequence.
 */
export function TokenBudget() {
  const t = useTokens()
  const { values, set } = useParams({ side: 256 as 256 | 512 | 1024, factor: 16 as 4 | 8 | 16 | 32, codes: 1024 })
  const { side, factor, codes } = values
  const curves = useMemo(
    () =>
      SIDES.map((s, i) => ({
        name: `$${s.value} \\times ${s.value}$ image`,
        x: LOG_F,
        y: LOG_F.map((lf) => (s.value / 2 ** lf) ** 2),
        colour: [t.tab0, t.tab1, t.tab2][i] ?? t.fg,
      })),
    [t],
  )
  const tokens = (side / factor) ** 2
  const bits = tokens * Math.log2(codes)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(curves),
          points(curves.map((c) => ({ x: c.x, y: c.y, colour: c.colour, size: 6 }))),
          points([{ name: 'chosen', x: [Math.log2(factor)], y: [tokens], colour: t.fg, symbol: 'diamond', size: 12 }]),
        ],
        {
          figure: fig,
          x: {
            label: 'downsampling factor f',
            limits: [1.8, 5.2],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? String(2 ** v) : ''),
          },
          y: { label: 'tokens per image', scale: 'log', limits: [32, 70000] },
        },
      ),
    [curves, factor, tokens, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How many tokens an image costs"
      caption="Tokens per image against the tokeniser's downsampling factor $f$, for three image sides (log scale). Halving $f$ quadruples the sequence and multiplies the attention pairs per layer by sixteen. The diamond is the chosen setting; the readouts give its bits per image for a codebook of $K$ entries and the compression against raw 8-bit RGB pixels. VQGAN's default, $f = 16$ and $K = 1024$ at $256 \times 256$, gives 256 tokens of 10 bits each."
      controls={
        <>
          <Choice label="image side $s$" value={side} options={SIDES} onChange={(v) => set({ side: v })} />
          <Choice label="downsampling $f$" value={factor} options={FACTORS} onChange={(v) => set({ factor: v })} />
          <NumberField
            label="codebook size $K$"
            value={codes}
            onChange={(v) => set({ codes: v })}
            min={2}
            max={262144}
            step={1}
            integer
            ladder={[512, 1024, 8192, 16384, 65536]}
          />
        </>
      }
      readouts={[
        { label: 'token grid', value: `${side / factor} × ${side / factor} = ${formatNumber(tokens)} tokens` },
        {
          label: 'bits per image',
          value: `${formatNumber(tokens)} × log2 ${codes} = ${formatNumber(Math.round(bits))}`,
        },
        { label: 'raw 8-bit RGB bits', value: formatNumber(side * side * 24) },
        { label: 'compression', value: `${formatNumber(Math.round((side * side * 24) / bits))} : 1` },
        { label: 'attention pairs per layer', value: formatNumber(tokens * tokens) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}

import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { sinusoidalPositions } from 'omai-engine/nn'
import { toArray } from 'omai-engine/tensor'

export function EncodingHeatmap() {
  const tk = useTokens()
  const { values, set } = useParams({ positions: 48, d: 32, logBase: 4 })
  const base = 10 ** values.logBase
  /** PE[pos, 2i] = sin(pos / base^(2i/d)), PE[pos, 2i+1] = cos(pos / base^(2i/d)). */
  const z = useMemo(
    () => toArray(sinusoidalPositions(values.positions, values.d, { base })) as number[][],
    [values.positions, values.d, base],
  )
  const build = useCallback(
    (fig: Figure) => {
      const dims = Array.from({ length: values.d }, (_, j) => j)
      const rows = Array.from({ length: values.positions }, (_, p) => p)
      return cartesian(
        [
          heatmap(z, {
            x: dims,
            y: rows,
            smooth: 'cells',
            ramp: [...palette.diverging.negative, palette.diverging.midpoint[tk.mode], ...palette.diverging.positive],
            range: [-1, 1],
            centre: 0,
            label: 'PE',
          }),
        ],
        {
          figure: fig,
          x: { label: 'dimension', limits: [-0.5, values.d - 0.5] },
          y: { label: 'position', limits: [-0.5, values.positions - 0.5] },
        },
      )
    },
    [z, values.d, values.positions, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sinusoidal positional encoding"
      caption="Each row is one position $t$ and each column one dimension of the encoding. Columns come in ($\sin$, $\cos$) pairs at a shared frequency. Low dimensions oscillate fast and high dimensions slowly, so each row is a distinct pattern. A smaller base raises every frequency."
      controls={
        <>
          <NumberField
            label="positions"
            value={values.positions}
            onChange={(v) => set({ positions: v })}
            min={8}
            max={64}
            step={1}
            integer
          />
          <NumberField
            label="$d_{\text{model}}$"
            value={values.d}
            onChange={(v) => set({ d: v })}
            min={8}
            max={64}
            step={2}
            integer
          />
          <NumberField
            label="base"
            value={base}
            onChange={(v) => set({ logBase: Math.round(Math.log10(v) * 10) / 10 })}
            min={10}
            max={1e5}
            log
            format={(v) => Math.round(v).toLocaleString()}
          />
        </>
      }
    >
      <ResponsiveChart aspect={720 / 380} narrowAspect={1} build={build} />
    </FigureFrame>
  )
}

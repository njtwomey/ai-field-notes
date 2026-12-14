import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ControlPanel, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { alibiBias, alibiSlopes, causalMask } from 'omai-engine/nn'
import { toFlat } from 'omai-engine/tensor'

const BIAS_T = 24
const range = (n: number) => Array.from({ length: n }, (_, i) => i)
const POS = range(BIAS_T)
const OFFSETS = range(61).map((r) => r - 60)
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

export function AlibiBias() {
  const tk = useTokens()
  const { values, set } = useParams({ heads: 8, head: 1 })
  const { heads, head } = values
  const h = Math.min(head, heads) - 1
  const slopes = useMemo(() => alibiSlopes(heads), [heads])
  const currentSlope = slopes[h]

  const grid = useMemo(() => {
    const raw = toFlat(alibiBias(heads, BIAS_T, BIAS_T, true)).slice(h * BIAS_T * BIAS_T, (h + 1) * BIAS_T * BIAS_T)
    const mask = toFlat(causalMask(BIAS_T))
    return range(BIAS_T)
      .map((i) => range(BIAS_T).map((j) => (mask[i * BIAS_T + j] ? raw[i * BIAS_T + j] : NaN)))
      .reverse()
  }, [heads, h])

  const halfLife = Math.LN2 / currentSlope
  const maxPenalty = -currentSlope * (BIAS_T - 1)

  const matrix = useCallback(
    (fig: Figure) =>
      cartesian([heatmap(grid, { x: POS, y: POS, smooth: 'cells', ramp: palette.sequential, label: 'bias' })], {
        figure: fig,
        aspect: 'equal',
        x: { label: 'key position $j$', limits: [-0.5, BIAS_T - 0.5] },
        y: {
          label: 'query position $i$ (top: 0)',
          limits: [-0.5, BIAS_T - 0.5],
          format: (v) => String(BIAS_T - 1 - v),
        },
      }),
    [grid],
  )
  const biasLines = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = slopes.map((m, k) => ({
        name: `head ${k + 1}`,
        x: OFFSETS,
        y: OFFSETS.map((r) => m * r),
        ...(k === h ? { colour: tk.fg, width: 2.5 } : { colour: slotColour(tk, k % 8), width: 1, opacity: 0.45 }),
      }))
      // The active head is drawn last, on top of the others.
      const active = curves.splice(h, 1)
      return cartesian([lines([...curves, ...active])], {
        figure: fig,
        x: { label: 'relative offset (key − query)', limits: [-60, 0] },
        y: { label: 'bias $-m_h \\cdot (i - j)$', limits: [-40, 0] },
      })
    },
    [slopes, h, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="ALiBi geometric head biases"
      purpose="ALiBi penalises distance linearly with geometric slope $m_h = 2^{-8h/H}$. Some heads have steep slopes (acting locally), while others have gentle slopes (attending across long context horizons)."
      controls={
        <ControlPanel title="Heads" columns={2} collapsible={false}>
          <NumberField
            label="total heads $H$"
            value={heads}
            onChange={(v) => set({ heads: v })}
            min={1}
            max={16}
            step={1}
            integer
          />
          <NumberField
            label="active head $h$"
            value={head}
            onChange={(v) => set({ head: v })}
            min={1}
            max={16}
            step={1}
            integer
          />
        </ControlPanel>
      }
      readouts={[
        { label: `head ${h + 1} slope $m_{${h + 1}}$`, value: formatNumber(currentSlope) },
        { label: 'attention half-life', value: `${formatNumber(halfLife)} tokens` },
        { label: `penalty at offset −${BIAS_T - 1}`, value: formatNumber(maxPenalty) },
        { label: 'steepest head ($h = 1$)', value: formatNumber(slopes[0]) },
        { label: `gentlest head ($h$ = ${heads})`, value: formatNumber(slopes[heads - 1]) },
      ]}
      caption="Left: the causal bias matrix for head $h$ over sequence length 24. Future tokens (upper triangle) are masked out; past tokens are penalised linearly in distance. Right: the linear bias curves for all heads, the active head in ink. Head 1 (steepest, shortest half-life) focuses on immediate neighbours, while head $H$ attends across long distances."
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={matrix} />
        <ResponsiveChart className="min-w-0" aspect={1} build={biasLines} />
      </div>
    </FigureFrame>
  )
}

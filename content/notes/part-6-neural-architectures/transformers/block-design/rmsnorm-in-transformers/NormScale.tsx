import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { D, H, normDepthProfile, SEEDS, T } from '../_shared/norm-depth'

/** Residual-stream scale and the sublayer input through depth, LayerNorm against RMSNorm, in a pre-norm stack. */
export function NormScale() {
  const tk = useTokens()
  const { values, set } = useParams({ depth: 24, offset: 1 })
  const L = values.depth
  const profiles = useMemo(
    () => ({ layer: normDepthProfile(L, 'layer', values.offset), rms: normDepthProfile(L, 'rms', values.offset) }),
    [L, values.offset],
  )
  const layers = useMemo(() => Array.from({ length: L }, (_, i) => i + 1), [L])
  const xRange = fitRange(layers, [0, 1], 0.02)
  const scaleRange = useHeldRange(
    [0, fitRange([0, ...profiles.layer.stream, ...profiles.rms.stream, 1], [0, 1], 0.02)[1]],
    String(L),
  )

  const scale = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'stream, LayerNorm model', x: layers, y: profiles.layer.stream, colour: tk.tab0 },
            { name: 'stream, RMSNorm model', x: layers, y: profiles.rms.stream, colour: tk.tab1, dash: 'dashed' },
            { name: 'sublayer input, both', x: layers, y: profiles.rms.input, colour: tk.muted },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'block', limits: xRange },
          y: { label: 'RMS of activations', limits: scaleRange },
        },
      ),
    [layers, profiles, xRange, scaleRange, tk],
  )

  const share = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'LayerNorm', x: layers, y: profiles.layer.meanShare, colour: tk.tab0 },
            { name: 'RMSNorm', x: layers, y: profiles.rms.meanShare, colour: tk.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'block', limits: xRange },
          y: { label: 'share of sublayer input along $\\mathbf{1}$', limits: [0, 1] },
        },
      ),
    [layers, profiles, xRange, tk],
  )

  const mu2 = values.offset ** 2
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Activation scale through depth, LayerNorm against RMSNorm"
      purpose="Change the depth and the common offset of the input embeddings to compare how the residual stream grows and what each normalisation passes to the next sublayer."
      caption={`A pre-norm stack of $L$ residual blocks at initialisation, each a ReLU feed-forward branch of width ${D} → ${H} → ${D}, run on ${T} tokens whose embeddings are standard normal plus a common offset $\\mu$ in every coordinate; averaged over ${SEEDS} random draws. Left: the residual stream grows with depth at the same rate in both models, and both normalisations hand the sublayer an input of RMS 1. Right: the share of the sublayer input's squared norm that lies along the all-ones direction, $d \\cdot \\mathrm{mean}(\\mathbf{u})^2 / \\lVert \\mathbf{u} \\rVert^2$ for an input $\\mathbf{u}$ of width $d$. LayerNorm removes it. RMSNorm passes it on: at block 1 it is about $\\mu^2/(1 + \\mu^2)$, and it shrinks with depth because the branches add new directions while the offset stays fixed.`}
      controls={
        <>
          <NumberField
            label="depth $L$"
            value={values.depth}
            onChange={(v) => set({ depth: v })}
            min={2}
            max={64}
            step={1}
            integer
            ladder={[6, 12, 24, 48]}
          />
          <NumberField
            label="embedding offset $\mu$"
            value={values.offset}
            onChange={(v) => set({ offset: v })}
            min={0}
            max={4}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'stream RMS at block $L$, LayerNorm', value: formatNumber(profiles.layer.stream[L - 1] ?? 0) },
        { label: 'stream RMS at block $L$, RMSNorm', value: formatNumber(profiles.rms.stream[L - 1] ?? 0) },
        { label: 'share along $\\mathbf{1}$ at block 1, RMSNorm', value: formatNumber(profiles.rms.meanShare[0] ?? 0) },
        { label: '$\\mu^2 / (1 + \\mu^2)$', value: formatNumber(mu2 / (1 + mu2)) },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.3} build={scale} />
        <ResponsiveChart className="min-w-0" aspect={1.3} build={share} />
      </div>
    </FigureFrame>
  )
}

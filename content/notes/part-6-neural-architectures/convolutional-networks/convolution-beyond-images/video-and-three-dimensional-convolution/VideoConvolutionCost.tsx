import { useCallback, useMemo } from 'react'
import { bars, cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { layerCost, type LayerSpec } from 'omai-engine/nn'

const LABELS = ['2-D, each frame', '3-D', '(2+1)-D', 'channel-separated']

/**
 * Parameters and multiply-accumulates of four ways to build one spatiotemporal convolution layer on a clip of T
 * frames of S × S pixels, from C to C' channels, with a k × k spatial and k_t temporal kernel and same padding.
 */
export function VideoConvolutionCost() {
  const t = useTokens()
  const { values, set } = useParams({ frames: 16, size: 56, kernel: 3, temporal: 3, cin: 64, cout: 128 })
  const { frames, size, kernel: k, temporal: kt, cin, cout } = values

  const costs = useMemo(() => {
    // One example's input, channels first; every layer keeps the clip's shape (same padding, stride 1).
    const clip = (channels: number) => [channels, frames, size, size]
    const sp = Math.floor((k - 1) / 2)
    const tp = Math.floor((kt - 1) / 2)
    const conv = (spec: Omit<Extract<LayerSpec, { kind: 'conv' }>, 'kind'>, channels: number) => {
      const c = layerCost({ kind: 'conv', ...spec }, clip(channels))
      return { params: c.params, macs: c.multiplyAdds }
    }
    const perFrame = conv({ outChannels: cout, kernel: [1, k, k], padding: [0, sp, sp] }, cin)
    const full = conv({ outChannels: cout, kernel: [kt, k, k], padding: [tp, sp, sp] }, cin)
    // Tran et al. (2018): M intermediate channels give the (2+1)-D block about the 3-D layer's parameter count.
    const M = Math.max(1, Math.floor((kt * k * k * cin * cout) / (k * k * cin + kt * cout)))
    const spatial = conv({ outChannels: M, kernel: [1, k, k], padding: [0, sp, sp] }, cin)
    const temporal = conv({ outChannels: cout, kernel: [kt, 1, 1], padding: [tp, 0, 0] }, M)
    const depthwise = conv({ outChannels: cin, groups: cin, kernel: [kt, k, k], padding: [tp, sp, sp] }, cin)
    const pointwise = conv({ outChannels: cout, kernel: [1, 1, 1] }, cin)
    const rows = [
      perFrame,
      full,
      { params: spatial.params + temporal.params, macs: spatial.macs + temporal.macs },
      { params: depthwise.params + pointwise.params, macs: depthwise.macs + pointwise.macs },
    ]
    return { rows, M }
  }, [frames, size, k, kt, cin, cout])

  const buildParams = useCallback(
    (fig: Figure) =>
      cartesian(
        [bars(LABELS, [{ name: 'parameters', values: costs.rows.map((r) => r.params / 1e3), colour: t.tab0 }])],
        {
          figure: fig,
          title: 'parameters',
          x: { label: 'layer' },
          y: { label: 'parameters (thousands)' },
        },
      ),
    [t, costs],
  )
  const buildMacs = useCallback(
    (fig: Figure) =>
      cartesian(
        [bars(LABELS, [{ name: 'multiply-accumulates', values: costs.rows.map((r) => r.macs / 1e9), colour: t.tab1 }])],
        {
          figure: fig,
          title: 'multiply-accumulates per clip',
          x: { label: 'layer' },
          y: { label: 'multiply-accumulates (billions)' },
        },
      ),
    [t, costs],
  )
  const [perFrame, full, factored, separated] = costs.rows
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What a spatiotemporal layer costs"
      controls={
        <>
          <NumberField
            label="frames $T$"
            value={frames}
            onChange={(v) => set({ frames: v })}
            min={1}
            max={64}
            integer
            ladder={[8, 16, 32, 64]}
          />
          <NumberField
            label="frame size $S$ (pixels)"
            value={size}
            onChange={(v) => set({ size: v })}
            min={7}
            max={224}
            integer
            ladder={[28, 56, 112, 224]}
          />
          <NumberField
            label="spatial kernel $k$"
            value={k}
            onChange={(v) => set({ kernel: v })}
            min={1}
            max={7}
            integer
            ladder={[1, 3, 5, 7]}
          />
          <NumberField
            label="temporal kernel $k_t$"
            value={kt}
            onChange={(v) => set({ temporal: v })}
            min={1}
            max={7}
            integer
            ladder={[1, 3, 5]}
          />
          <NumberField
            label="input channels $C$"
            value={cin}
            onChange={(v) => set({ cin: v })}
            min={1}
            max={1024}
            integer
            ladder={[3, 64, 128, 256]}
          />
          <NumberField
            label="output channels $C'$"
            value={cout}
            onChange={(v) => set({ cout: v })}
            min={1}
            max={1024}
            integer
            ladder={[64, 128, 256, 512]}
          />
        </>
      }
      caption="Parameters and multiply-accumulates per clip of one convolution layer from $C$ to $C'$ channels on $T$ frames of $S \times S$ pixels, with same padding, counted from each layer's geometry. 2-D, each frame: a $1 \times k \times k$ kernel applied to every frame. 3-D: a $k_t \times k \times k$ kernel. (2+1)-D: a $1 \times k \times k$ convolution to $M$ channels, then a $k_t \times 1 \times 1$ convolution, with $M$ chosen so the pair has about as many parameters as the 3-D layer. Channel-separated: a depthwise $k_t \times k \times k$ convolution, one kernel per channel, then a 1 × 1 × 1 convolution that mixes channels. At the defaults (a C3D-sized layer from 64 to 128 channels on 16 frames of 56 × 56) the 3-D layer costs $k_t = 3$ times the per-frame layer; the channel-separated layer costs about a seventh of the per-frame layer. Every cost except the parameter counts grows in proportion to $T S^2$."
      readouts={[
        { label: '3-D ÷ 2-D per frame', value: `${formatNumber(full.macs / perFrame.macs)} × the compute` },
        { label: 'intermediate channels $M$', value: String(costs.M) },
        {
          label: '(2+1)-D',
          value: `${formatNumber(factored.params / 1e3)} k parameters, ${formatNumber(factored.macs / 1e9)} G multiply-accumulates`,
        },
        {
          label: '3-D',
          value: `${formatNumber(full.params / 1e3)} k parameters, ${formatNumber(full.macs / 1e9)} G multiply-accumulates`,
        },
        {
          label: 'channel-separated',
          value: `${formatNumber(separated.params / 1e3)} k parameters, ${formatNumber(separated.macs / 1e9)} G multiply-accumulates`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 240} narrowAspect={350 / 240} build={buildParams} />
        <ResponsiveChart className="min-w-0" aspect={720 / 240} narrowAspect={350 / 240} build={buildMacs} />
      </div>
    </FigureFrame>
  )
}

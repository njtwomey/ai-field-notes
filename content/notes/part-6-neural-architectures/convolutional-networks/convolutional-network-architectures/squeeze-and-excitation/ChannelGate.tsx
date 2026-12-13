import { useCallback, useMemo } from 'react'
import { bars, cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import palette from '@design/palette.json'
import { FigureFrame, NumberField, Readouts, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { matmul, mean, relu, sigmoid, tensor, toFlat } from 'omai-engine/tensor'

const N = 12
const CELLS = Array.from({ length: N }, (_, i) => i)

/** Four fixed channel patterns whose means at strength 1 are 1, 4, 0.5 and 0 (the worked example's squeeze). */
const PATTERNS: number[][][] = (() => {
  const stripes = CELLS.map(() => CELLS.map((j) => (j % 2 === 0 ? 2 : 0)))
  const bumpRaw = CELLS.map((i) => CELLS.map((j) => Math.exp(-((i - 5.5) ** 2 + (j - 5.5) ** 2) / 18)))
  const bumpMean = bumpRaw.flat().reduce((a, b) => a + b, 0) / (N * N)
  const bump = bumpRaw.map((row) => row.map((v) => (4 * v) / bumpMean))
  const diagonal = CELLS.map((i) => CELLS.map((j) => ((i + j) % 4 < 2 ? 1 : 0)))
  const checker = CELLS.map((i) => CELLS.map((j) => ((i + j) % 2 === 0 ? 1 : -1)))
  return [stripes, bump, diagonal, checker]
})()

/** Excitation weights of the worked example: W₁ is 2 × 4 (reduction r = 2), W₂ is 4 × 2, no biases. */
const W1 = tensor([
  [1, 0.5, -1, 0],
  [-1, 0, 2, 1],
])
const W2 = tensor([
  [0.8, 0],
  [-0.4, 1],
  [0.6, -1],
  [0, 0.5],
])
const NAMES = ['channel 1', 'channel 2', 'channel 3', 'channel 4']

/** A squeeze-and-excitation gate on four channels: average-pool, bottleneck MLP, sigmoid, rescale. */
export function ChannelGate() {
  const t = useTokens()
  const { values, set } = useParams({ a1: 1, a2: 1, a3: 1, a4: 1, channels: 256, reduction: 16 })
  const { a1, a2, a3, a4 } = values

  const gate = useMemo(() => {
    const strengths = [a1, a2, a3, a4]
    const maps = PATTERNS.map((p, c) => p.map((row) => row.map((v) => (strengths[c] ?? 0) * v)))
    // Squeeze: each channel's mean; excitation: s = σ(W₂ ReLU(W₁ z)).
    const z = maps.map((m) => toFlat(mean(tensor(m)))[0] ?? 0)
    const s = toFlat(sigmoid(matmul(W2, relu(matmul(W1, tensor(z))))))
    const gated = maps.map((m, c) => m.map((row) => row.map((v) => (s[c] ?? 0) * v)))
    const peak = Math.max(1e-9, ...maps.map((m) => Math.max(...m.flat().map(Math.abs))))
    return { z, s, gated, range: [-peak, peak] as [number, number] }
  }, [a1, a2, a3, a4])

  const C = values.channels
  const hiddenWidth = Math.max(1, Math.floor(C / values.reduction))
  const seParams = 2 * C * hiddenWidth + hiddenWidth + C
  const convParams = 9 * C * C

  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
    [t.mode],
  )
  const builders = useMemo(
    () =>
      gate.gated.map(
        (m, c) => (fig: Figure) =>
          cartesian(
            [
              heatmap([...m].reverse(), {
                x: CELLS,
                y: CELLS,
                smooth: 'cells',
                ramp,
                centre: 0,
                range: gate.range,
                colourBar: c === 3,
                label: 'gated value',
              }),
            ],
            {
              figure: fig,
              title: `${NAMES[c]} × ${formatNumber(gate.s[c] ?? 0)}`,
              aspect: 'equal',
              x: { label: 'column', limits: [-0.5, N - 0.5] },
              y: {
                label: 'row',
                limits: [-0.5, N - 0.5],
                format: (v) => (Number.isInteger(v) ? formatNumber(N - 1 - v) : ''),
              },
              legend: false,
            },
          ),
      ),
    [gate, ramp],
  )
  const buildSqueeze = useCallback(
    (fig: Figure) =>
      cartesian([bars(NAMES, [{ name: 'squeeze $z$', values: gate.z, colour: t.tab0 }])], {
        figure: fig,
        title: 'squeeze: channel means',
        x: { label: 'channel' },
        y: { label: 'squeeze $z_c$', limits: [0, Math.max(1, ...gate.z) * 1.05] },
        legend: false,
      }),
    [gate, t],
  )
  const buildGates = useCallback(
    (fig: Figure) =>
      cartesian([bars(NAMES, [{ name: 'gate $s$', values: gate.s, colour: t.tab1 }])], {
        figure: fig,
        title: 'excitation: gates',
        x: { label: 'channel' },
        y: { label: 'gate $s_c$', limits: [0, 1] },
        legend: false,
      }),
    [gate, t],
  )
  const strength = (key: 'a1' | 'a2' | 'a3' | 'a4', c: number) => (
    <NumberField
      label={`strength of channel ${c}`}
      value={values[key]}
      onChange={(v) => set({ [key]: v })}
      min={0}
      max={3}
      step={0.05}
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A squeeze-and-excitation gate on four channels"
      caption="Top: four channels of a feature map after the gate, $s_c \cdot u_c$, on one signed colour scale whose ends are the largest input value, so a channel fades as its gate falls. Bottom: the squeeze $z_c$ (the channel's mean over its 12 × 12 grid) and the gate $s_c = \sigma((W_2 \,\mathrm{ReLU}(W_1 z))_c)$, with the worked example's fixed weights and $r = 2$. The defaults reproduce the worked example: channel 2 has the largest mean but gets the smallest gate, 0.27, because the gate of a channel depends on the whole vector $z$. Raise the strength of channel 3 and watch channel 2 recover and channel 4 change although its own input did not move. The readouts count the weights an SE block adds at $C$ channels and reduction $r$, beside a 3 × 3 convolution at the same width."
      controls={
        <>
          {strength('a1', 1)}
          {strength('a2', 2)}
          {strength('a3', 3)}
          {strength('a4', 4)}
          <NumberField
            label="channels $C$ (for the cost)"
            value={C}
            onChange={(v) => set({ channels: v })}
            min={4}
            max={4096}
            integer
            ladder={[64, 256, 1024, 2048]}
          />
          <NumberField
            label="reduction ratio $r$"
            value={values.reduction}
            onChange={(v) => set({ reduction: v })}
            min={1}
            max={64}
            integer
            ladder={[4, 8, 16, 32]}
          />
        </>
      }
    >
      <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
        {builders.map((build, c) => (
          <ResponsiveChart key={NAMES[c]} className="min-w-0" square build={build} />
        ))}
      </div>
      <div className="mt-3 grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={350 / 220} narrowAspect={350 / 220} build={buildSqueeze} />
        <ResponsiveChart className="min-w-0" aspect={350 / 220} narrowAspect={350 / 220} build={buildGates} />
      </div>
      <div className="mt-3 grid gap-4 md:grid-cols-2">
        <div>
          <div className="mb-1 text-xs font-medium text-muted-foreground">this gate</div>
          <Readouts items={gate.s.map((v, c) => ({ label: `$s_${c + 1}$`, value: formatNumber(v) }))} />
        </div>
        <div>
          <div className="mb-1 text-xs font-medium text-muted-foreground">cost at C, r</div>
          <Readouts
            items={[
              { label: 'hidden width $C/r$', value: hiddenWidth },
              { label: 'SE parameters', value: formatNumber(seParams) },
              { label: '3 × 3 convolution weights, $9C^2$', value: formatNumber(convParams) },
              { label: 'ratio', value: `${formatNumber((100 * seParams) / convParams)}%` },
            ]}
          />
        </div>
      </div>
    </FigureFrame>
  )
}

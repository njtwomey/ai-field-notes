import { useCallback, useMemo } from 'react'
import { cartesian, histogram } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { audioTokenRates } from '../_shared/multimodal-tokens'

const LABELS = ['mel frames', 'encoder frames', 'tokens after pooling', 'codec frames', 'codec tokens, all levels']
const g1 = (v: number) => formatNumber(Number(v.toFixed(1)))

/**
 * Tokens per second of audio on the continuous route (mel frames, a striding encoder, a pooling layer, one token per
 * pooled frame) and the discrete route (codec frames, and one token per residual level of each frame).
 */
export function AudioTokenRates() {
  const t = useTokens()
  const { values, set } = useParams({
    hopMs: 10,
    encoderStride: 2,
    poolStride: 2,
    codecRate: 12.5,
    levels: 8,
    codebookSize: 2048,
    seconds: 30,
  })
  const r = useMemo(() => audioTokenRates(values), [values])
  const heights = useMemo(() => [r.mel, r.encoder, r.pooled, r.codecFrames, r.codecTokens], [r])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram([0, 1, 2], {
            bins: [0, 1, 2].flatMap((k) => [k - 0.4, k + 0.4]),
            weights: heights.slice(0, 3),
            name: 'encoder features through a projector',
            colour: t.tab0,
          }),
          histogram([3, 4], {
            bins: [3, 4].flatMap((k) => [k - 0.4, k + 0.4]),
            weights: heights.slice(3),
            name: 'codec tokens',
            colour: t.tab1,
          }),
        ],
        {
          figure: fig,
          x: {
            label: 'stage',
            limits: [-0.6, 4.6],
            ticks: { interval: 1 },
            format: (v: number) => (Math.abs(v - Math.round(v)) < 1e-6 ? (LABELS[Math.round(v)] ?? '') : ''),
          },
          y: { label: 'per second of audio', limits: [0, Math.max(...heights) * 1.1] },
        },
      ),
    [heights, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How many tokens a second of speech costs"
      caption="Left bars: the continuous route. A mel spectrogram with a hop of $h$ milliseconds has $1000/h$ frames per second; an encoder that strides by 2 and a pooling layer that strides by 2 leave a quarter of them, each projected to one token (Whisper's encoder with Qwen-Audio's pooling gives 25 per second, one per 40 ms). Right bars: the discrete route. A codec emits frames at a fixed rate, and each frame has one token per residual level; flattened into one sequence, a second of audio costs rate × levels tokens. The defaults are Moshi's Mimi codec: 12.5 frames per second with 8 codebooks of 2048 entries. The bit rate counts $\log_2$ of the codebook size per token."
      controls={
        <>
          <NumberField
            label="mel hop $h$ (ms)"
            value={values.hopMs}
            onChange={(v) => set({ hopMs: v })}
            min={5}
            max={40}
            step={1}
            integer
          />
          <NumberField
            label="encoder stride"
            value={values.encoderStride}
            onChange={(v) => set({ encoderStride: v })}
            min={1}
            max={8}
            step={1}
            integer
          />
          <NumberField
            label="pooling stride"
            value={values.poolStride}
            onChange={(v) => set({ poolStride: v })}
            min={1}
            max={8}
            step={1}
            integer
          />
          <NumberField
            label="codec frames per second"
            value={values.codecRate}
            onChange={(v) => set({ codecRate: v })}
            min={5}
            max={100}
            step={0.5}
            ladder={[12.5, 25, 50, 75]}
          />
          <NumberField
            label="residual levels"
            value={values.levels}
            onChange={(v) => set({ levels: v })}
            min={1}
            max={32}
            step={1}
            integer
          />
          <NumberField
            label="codebook size"
            value={values.codebookSize}
            onChange={(v) => set({ codebookSize: v })}
            min={2}
            max={65536}
            step={1}
            integer
            ladder={[1024, 2048, 4096]}
          />
          <NumberField
            label="clip length (s)"
            value={values.seconds}
            onChange={(v) => set({ seconds: v })}
            min={1}
            max={600}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'projector tokens in the clip', value: formatNumber(Math.round(r.pooled * values.seconds)) },
        { label: 'codec tokens in the clip', value: formatNumber(Math.round(r.codecTokens * values.seconds)) },
        { label: 'codec steps in the clip', value: formatNumber(Math.round(r.codecFrames * values.seconds)) },
        { label: 'codec bit rate (kbit/s)', value: g1(r.bitsPerSecond / 1000) },
        {
          label: 'compression against 16-bit, 16 kHz audio',
          value: `${formatNumber(Math.round(256000 / r.bitsPerSecond))} ×`,
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

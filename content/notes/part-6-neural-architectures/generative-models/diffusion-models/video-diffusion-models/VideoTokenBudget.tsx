import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { videoTokens } from '../_shared/token-costs'

const DURATIONS = Array.from({ length: 121 }, (_, i) => 0.25 + (i * 19.75) / 120)
const big = (v: number) =>
  v >= 1e9
    ? `${formatNumber(Number((v / 1e9).toFixed(2)))} × 10⁹`
    : v >= 1e6
      ? `${formatNumber(Number((v / 1e6).toFixed(1)))} × 10⁶`
      : formatNumber(Math.round(v))

/**
 * How many tokens a video latent has, and how many query-key pairs one attention layer scores, as the clip grows.
 * Frames are compressed by the autoencoder's spatial and temporal factors and the latent frames are cut into p × p
 * patches. Full space-time attention scores every pair of tokens; factorised attention scores pairs within a latent
 * frame and pairs along time at one patch position.
 */
export function VideoTokenBudget() {
  const t = useTokens()
  const { values, set } = useParams({ seconds: 5, fps: 24, side: 512, spatial: 8, temporal: 4, patch: 2 })
  const setup = useMemo(
    () => ({
      fps: values.fps,
      height: values.side,
      width: values.side,
      spatial: values.spatial,
      temporal: values.temporal,
      patch: values.patch,
    }),
    [values.fps, values.side, values.spatial, values.temporal, values.patch],
  )
  const curve = useMemo(() => DURATIONS.map((seconds) => videoTokens({ ...setup, seconds })), [setup])
  const now = videoTokens({ ...setup, seconds: values.seconds })
  const top = Math.max(...curve.map((c) => c.tokens)) / 1000

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'tokens of the video latent',
              x: DURATIONS,
              y: curve.map((c) => c.tokens / 1000),
              colour: t.tab0,
              step: 'end',
            },
            {
              name: 'tokens of one image at this resolution',
              x: [DURATIONS[0] ?? 0, DURATIONS.at(-1) ?? 20],
              y: [now.perFrame / 1000, now.perFrame / 1000],
              colour: t.muted,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'this clip',
              x: [values.seconds],
              y: [now.tokens / 1000],
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'clip length (seconds)', limits: [0, 20] },
          y: { label: 'thousands of tokens', limits: [0, top * 1.05] },
        },
      ),
    [curve, now, values.seconds, top, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The token budget of a video latent"
      caption="A clip of $T$ seconds at $f$ frames per second and $H \times W$ pixels becomes a latent of $\lceil Tf / \text{temporal} \rceil$ frames of $(H / \text{spatial}) \times (W / \text{spatial})$ positions, cut into $p \times p$ patches. Tokens grow linearly with duration (blue, against one image in grey) and with the number of pixels per frame. One layer of full space-time attention scores the square of the token count; factorised attention scores pairs within each latent frame and pairs along time, far fewer for long clips. The defaults are the worked example in the text: 5 s at 24 fps and $512 \times 512$, $8 \times 8$ spatial and $4\times$ temporal compression, $2 \times 2$ patches. Drag the vertical line to change the clip length; the diamond marks this clip."
      controls={
        <>
          <NumberField
            label="seconds"
            value={values.seconds}
            onChange={(v) => set({ seconds: v })}
            min={0.25}
            max={20}
            step={0.25}
          />
          <NumberField
            label="frames per second"
            value={values.fps}
            onChange={(v) => set({ fps: v })}
            min={1}
            max={60}
            step={1}
            integer
          />
          <NumberField
            label="frame side (pixels)"
            value={values.side}
            onChange={(v) => set({ side: v })}
            min={64}
            max={2048}
            step={64}
            integer
          />
          <NumberField
            label="spatial compression"
            value={values.spatial}
            onChange={(v) => set({ spatial: v })}
            min={1}
            max={32}
            step={1}
            integer
          />
          <NumberField
            label="temporal compression"
            value={values.temporal}
            onChange={(v) => set({ temporal: v })}
            min={1}
            max={16}
            step={1}
            integer
          />
          <NumberField
            label="patch side $p$"
            value={values.patch}
            onChange={(v) => set({ patch: v })}
            min={1}
            max={8}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'frames → latent frames', value: `${now.frames} → ${now.latentFrames}` },
        { label: 'latent frame', value: `${now.latentHeight} × ${now.latentWidth}, ${now.perFrame} tokens` },
        { label: 'tokens', value: big(now.tokens) },
        { label: 'pairs per layer: full 3-D attention', value: big(now.fullPairs) },
        { label: 'factorised (space, then time)', value: big(now.factorisedPairs) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab1}
            axis="x"
            value={values.seconds}
            onChange={(v) => set({ seconds: Math.max(0.25, Math.round(v * 4) / 4) })}
            min={0.25}
            max={20}
            step={0.25}
            label="clip length"
          />
        }
      />
    </FigureFrame>
  )
}

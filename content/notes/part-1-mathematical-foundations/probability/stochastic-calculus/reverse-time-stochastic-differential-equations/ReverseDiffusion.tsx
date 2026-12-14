import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  T_END,
  forwardParticles,
  joinPaths,
  normals,
  reverseParticles,
  sampleMixture,
  vpMixture,
  type ReverseKind,
} from '../_shared/sde'
import { linspace, toFlat } from 'omai-engine/tensor'

const STEPS = 250
const PARTICLES = 2000
/** Forward paths are simulated for the largest count once, so the field only chooses how many to draw. */
const MAX_PATHS = 50
const H = T_END / STEPS
const XS = toFlat(linspace(-4.5, 4.5, 181))
const BINS = 60

type Kind = Exclude<ReverseKind, 'ode'>
const KINDS: { value: Kind; label: string }[] = [
  { value: 'sde', label: '$f - g^2 \\nabla \\log p_t$' },
  { value: 'noscore', label: '$f$ only (no score)' },
]
/** Solver steps per frame: the player runs t from T_END back to 0 in STEPS / STRIDE frames. */
const STRIDE = 2
const FRAMES = STEPS / STRIDE + 1
const timeAt = (f: number) => T_END - f * STRIDE * H

/**
 * Forward noising of a two-mode density by dX = −½X dt + dW, and generation by the reverse-time SDE with the exact
 * score, started from N(0, 1) at t = 5. The lower panel compares the reverse particles at the chosen time with the
 * exact marginal p_t.
 */
export function ReverseDiffusion() {
  const tk = useTokens()
  const { values: state, set } = useParams({ kind: 'sde' as Kind, count: 14 })

  const forward = useMemo(() => forwardParticles(sampleMixture(MAX_PATHS, 31), STEPS, 32), [])
  const reverse = useMemo(() => reverseParticles(state.kind, normals(PARTICLES, 33), STEPS, 34), [state.kind])

  const pathCurves = useMemo(() => {
    const fTimes = forward.map((_, k) => k * H)
    const rTimes = reverse.map((_, k) => T_END - k * H)
    // Draw the first `count` of the simulated particles, so raising the count adds paths and keeps the others.
    const n = state.count
    const fw = joinPaths(Array.from({ length: n }, (_, i) => ({ x: fTimes, y: forward.map((s) => s[i]) })))
    const rv = joinPaths(Array.from({ length: n }, (_, i) => ({ x: rTimes, y: reverse.map((s) => s[i]) })))
    return [
      { name: 'forward: data → noise', ...fw, colour: tk.muted, width: 1, opacity: n > 1 ? 0.45 : 0.7 },
      { name: 'reverse: noise → data', ...rv, colour: tk.tab0, ...(n > 1 ? { width: 1, opacity: 0.45 } : {}) },
    ]
  }, [forward, reverse, state.count, tk])

  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  // A new reverse drift opens at t = 5, where the reverse run starts.
  useEffect(() => {
    pause()
    seek(0)
  }, [reverse, pause, seek])
  const k = Math.min(playback.frame * STRIDE, reverse.length - 1)
  const t = timeAt(playback.frame)
  const seekTime = (v: number) => {
    pause()
    seek(Math.round((T_END - v) / (STRIDE * H)))
  }
  const densityLayers = useMemo(() => {
    const xs = Array.from(reverse[k])
    // Scaled by all the particles, so those outside [−4.5, 4.5] still count in the total.
    const weight = BINS / (xs.length * 9)
    return [
      histogram(xs, {
        bins: BINS,
        range: [-4.5, 4.5],
        weights: xs.map(() => weight),
        name: 'reverse particles',
        colour: tk.tab0,
      }),
      lines([{ name: 'exact $p_t$', x: XS, y: XS.map((x) => vpMixture(x, t).p), colour: tk.fg }]),
    ]
  }, [reverse, k, t, tk])

  const right = useMemo(() => reverse[k].reduce((s, x) => s + (x > -0.25 ? 1 : 0), 0) / PARTICLES, [reverse, k])
  const target = useMemo(() => {
    let s = 0
    for (const x of XS) if (x > -0.25) s += vpMixture(x, t).p * (XS[1] - XS[0])
    return s
  }, [t])

  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian([lines(pathCurves)], {
        figure: fig,
        x: { label: '$t$', limits: [0, T_END] },
        y: { label: '$x$', limits: [-4.5, 4.5] },
      }),
    [pathCurves],
  )
  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(densityLayers, {
        figure: fig,
        x: { label: '$x$', limits: [-4.5, 4.5] },
        y: { label: 'density', limits: [0, 0.9] },
      }),
    [densityLayers],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Running a diffusion backwards with the score"
      caption="Grey: the forward process $dX = -\frac{1}{2} X\,dt + dW$ carries data from a two-mode density (35% near −2, 65% near 1.5) to $\mathcal{N}(0, 1)$ by $t = 5$. Colour: particles drawn from $\mathcal{N}(0, 1)$ at $t = 5$ and moved backwards by the reverse-time SDE, whose drift adds $g^2 \nabla \log p_t$, with the exact score of the noised mixture. The paths field sets how many paths of each kind are drawn, as light lines when there are several. The lower panel shows the reverse particles at the chosen time against the exact $p_t$. Without the score term the reverse particles never find the data: their spread grows instead. Play to run the reverse particles from $t = 5$ back to $t = 0$, or drag the vertical line to move in time."
      controls={
        <>
          <Choice label="reverse drift" value={state.kind} options={KINDS} onChange={(v) => set({ kind: v })} />
          <NumberField
            label="paths"
            value={state.count}
            onChange={(v) => set({ count: v })}
            min={1}
            max={MAX_PATHS}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `$t$ = ${formatNumber(timeAt(f))}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'share of particles right of −0.25', value: formatNumber(right) },
        { label: 'same share under $p_t$', value: formatNumber(target) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={720 / 260}
          narrowAspect={1.6}
          build={buildPaths}
          overlay={
            <DraggableLine
              colour={tk.tab1}
              axis="x"
              value={t}
              onChange={seekTime}
              min={0}
              max={T_END}
              step={H * STRIDE}
              label="$t$"
            />
          }
        />
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildDensity} />
      </div>
    </FigureFrame>
  )
}

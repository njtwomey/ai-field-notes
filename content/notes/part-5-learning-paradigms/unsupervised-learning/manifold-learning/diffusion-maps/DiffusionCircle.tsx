import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, histogram, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { rampPoints } from '../_shared/colour'
import { diffusionSpectrum, unevenCircle } from '../_shared/diffusion'

const N = 200
const M = 8
const L = Array.from({ length: M }, (_, l) => l + 1)
/** The diffusion times the player steps through: whole numbers from 1 to 400, spaced about evenly in log t. */
const TIMES = [...new Set([10, 50, 200, ...Array.from({ length: 300 }, (_, f) => Math.round(400 ** (f / 299)))])].sort(
  (a, b) => a - b,
)

/** Mean distance from the centre over the points with cos(theta) above and below zero, and its coefficient of variation. */
function radii(psi: number[][], theta: number[]) {
  const r = psi.map((p) => Math.hypot(p[0], p[1]))
  const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / Math.max(1, a.length)
  const m = mean(r)
  const sd = Math.sqrt(mean(r.map((v) => (v - m) ** 2)))
  return {
    cv: sd / m,
    dense: mean(r.filter((_, i) => Math.cos(theta[i]) > 0)),
    sparse: mean(r.filter((_, i) => Math.cos(theta[i]) <= 0)),
  }
}

export function DiffusionCircle() {
  const tk = useTokens()
  const data = useMemo(() => unevenCircle(N, 1), [])
  const { values: state, set } = useParams({ alpha: 1, bandwidth: 0.05 })
  const spectrum = useMemo(
    () => diffusionSpectrum(data.x, state.alpha, state.bandwidth, M),
    [data, state.alpha, state.bandwidth],
  )
  const shape = useMemo(() => radii(spectrum.psi, data.theta), [spectrum, data])
  const playback = usePlayback(TIMES.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [spectrum, pause, seek])
  const time = TIMES[Math.min(playback.frame, TIMES.length - 1)]
  const scale = useMemo(() => spectrum.lambda.map((v) => v ** time), [spectrum, time])
  const coords = useMemo(
    () => ({
      x: spectrum.psi.map((p) => scale[0] * p[0]),
      y: spectrum.psi.map((p) => scale[1] * p[1]),
    }),
    [spectrum, scale],
  )
  // The axes hold the t = 1 picture of this alpha and width, so larger t visibly shrinks the map.
  const key = `${state.alpha}:${state.bandwidth}`
  const reach = Math.max(
    ...spectrum.psi.map((p) => Math.max(Math.abs(p[0] * spectrum.lambda[0]), Math.abs(p[1] * spectrum.lambda[1]))),
  )
  const limits = useHeldRange(fitRange([-reach, reach]), key)

  const buildData = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            rampPoints(
              data.theta,
              data.x.map((r) => r[0]),
              data.x.map((r) => r[1]),
              'points (colour: angle)',
              { size: 5 },
            ),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-1.3, 1.3] },
          y: { label: '$x_2$', limits: [-1.3, 1.3] },
        },
      ),
    [data],
  )
  const buildMap = useCallback(
    (fig: Figure) =>
      cartesian([points(rampPoints(data.theta, coords.x, coords.y, 'diffusion map', { size: 5 }))], {
        figure: fig,
        aspect: 'equal',
        x: { label: '$\\lambda_1^t \\psi_1$', limits },
        y: { label: '$\\lambda_2^t \\psi_2$', limits },
      }),
    [data, coords, limits],
  )
  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(L, {
            bins: L.flatMap((l) => [l - 0.4, l + 0.4]),
            weights: scale.map((v) => Math.abs(v)),
            name: '$|\\lambda_l|^t$',
            colour: tk.tab0,
          }),
        ],
        {
          figure: fig,
          x: { label: 'eigenvector $l$', limits: [0.4, M + 0.6] },
          y: { label: '$|\\lambda_l|^t$', limits: [0, 1] },
        },
      ),
    [scale, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Diffusion coordinates of an unevenly sampled circle"
      playback={playback}
      controls={
        <>
          <NumberField
            label="$\alpha$ (density normalisation)"
            value={state.alpha}
            onChange={(alpha) => set({ alpha })}
            min={0}
            max={1}
            step={0.25}
            ladder={[0, 0.5, 1]}
          />
          <NumberField
            label="$\varepsilon$ / median squared distance"
            value={state.bandwidth}
            onChange={(bandwidth) => set({ bandwidth })}
            min={0.01}
            max={1}
            step={0.01}
            ladder={[0.02, 0.05, 0.1, 0.3]}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `$t$ = ${TIMES[f] ?? 1}`} />
          </div>
        </>
      }
      caption="Left: 200 points on a circle, sampled 5.7 times more densely at angle 0 (right) than at angle $\pi$ (left), coloured by angle. Middle: the diffusion map $(\lambda_1^t \psi_1, \lambda_2^t \psi_2)$ from the engine's diffusionMap, on axes fixed at $t = 1$. Right: how much of each eigenvector survives after $t$ steps, $|\lambda_l|^t$ (blue). With $\alpha = 1$ the map is a circle whatever the sampling (the distance from the centre varies by 5%). With $\alpha = 0$ the densely sampled half is pulled toward the centre, to a third of the radius of the sparse half. Play to run the diffusion time $t$ from 1 to 400, about evenly in $\log t$. Raising $t$ shrinks every coordinate by $\lambda_l^t$ and the higher ones fastest: at $t = 50$ and $\alpha = 1$ only the first two eigenvectors keep more than 3%."
      readouts={[
        {
          label: '$\\lambda_1$, $\\lambda_2$',
          value: `${formatNumber(spectrum.lambda[0])}, ${formatNumber(spectrum.lambda[1])}`,
        },
        { label: 'radius, dense / sparse half', value: formatNumber(shape.dense / shape.sparse) },
        { label: 'radius variation (CV)', value: formatNumber(shape.cv) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" square build={buildData} />
        <ResponsiveChart className="min-w-0" square build={buildMap} />
        <ResponsiveChart className="min-w-0" square build={buildSpectrum} />
      </div>
    </FigureFrame>
  )
}

import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, type Curve, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath, normal } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { interpolantCoefficients, interpolantDensity, type InterpolantPath, MIXTURE_1D } from '../_shared/exact-flows'

const TIMES = Array.from({ length: 101 }, (_, i) => i / 100)
/** The player's times, twice as fine as the heatmap's columns: TIMES[c] = FRAME_TIMES[2c]. */
const FRAMES = 201
const FRAME_TIMES = Array.from({ length: FRAMES }, (_, i) => i / (FRAMES - 1))
const XS = Array.from({ length: 141 }, (_, i) => -3.5 + (7 * i) / 140)
const PATHS = 12
/** Fixed endpoints of the drawn paths: noise x₀, data x₁ and the latent z. */
const X0 = Array.from(toFlat(normal(keyFromPath(0, 91), [PATHS])))
const X1 = Array.from(toFlat(MIXTURE_1D.sample(keyFromPath(0, 92), PATHS).x))
const Z = Array.from(toFlat(normal(keyFromPath(0, 93), [PATHS])))
const NOISE_DENSITY = XS.map((x) => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI))

const PATH_OPTIONS: { value: InterpolantPath; label: string }[] = [
  { value: 'linear', label: 'linear: $\\alpha = 1 - t$, $\\beta = t$' },
  { value: 'trigonometric', label: 'trigonometric: $\\alpha = \\cos(\\pi t/2)$, $\\beta = \\sin(\\pi t/2)$' },
  { value: 'vp', label: 'variance-preserving diffusion' },
]

/** The interpolant x_t = α_t x₀ + β_t x₁ + γ_t z between noise and a 1-D mixture: its coefficients and its density. */
export function InterpolantPaths() {
  const t = useTokens()
  const { values, set } = useParams({ path: 'linear' as InterpolantPath, a: 0 })
  const { path, a } = values

  const coefficients = useMemo(() => TIMES.map((s) => interpolantCoefficients(path, a, s)), [path, a])
  // The density at every player time, computed once per path and a; the heatmap takes every other column.
  const densities = useMemo(() => FRAME_TIMES.map((s) => interpolantDensity(MIXTURE_1D, path, a, s, XS)), [path, a])
  const field = useMemo(
    // Row r is x = XS[r] (row 0 at the bottom), column c is t = TIMES[c].
    () => XS.map((_, r) => TIMES.map((_, c) => densities[2 * c]?.[r] ?? 0)),
    [densities],
  )
  const top = useMemo(() => Math.max(...field.flat()), [field])
  const dataDensity = useMemo(() => interpolantDensity(MIXTURE_1D, 'linear', 0, 1, XS), [])

  // Play t from noise (0) to data (1); a new path or a returns to t = 0. The vertical line seeks the player.
  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [densities, pause, seek])
  const time = FRAME_TIMES[playback.frame] ?? 0
  const here = densities[playback.frame] ?? []
  const now = interpolantCoefficients(path, a, time)

  const buildField = useCallback(
    (fig: Figure) => {
      const curves = X0.map((x0, i): Curve => ({
        name: 'interpolant paths',
        x: TIMES,
        y: coefficients.map((c) => c.alpha * x0 + c.beta * (X1[i] ?? 0) + c.gamma * (Z[i] ?? 0)),
        colour: t.fg,
        width: 0.9,
        opacity: 0.7,
      }))
      return cartesian(
        [
          heatmap(field, { x: TIMES, y: XS, ramp: palette.sequential, range: [0, top], label: 'density $p_t(x)$' }),
          lines(curves),
        ],
        {
          figure: fig,
          title: 'Density of $x_t$',
          legend: false,
          x: { label: 'time $t$ (noise at 0, data at 1)', limits: [0, 1] },
          y: { label: '$x$', limits: [-3.5, 3.5] },
        },
      )
    },
    [field, top, coefficients, t],
  )

  const buildCoefficients = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$\\alpha_t$ (noise)', x: TIMES, y: coefficients.map((c) => c.alpha), colour: t.tab0, width: 2 },
            { name: '$\\beta_t$ (data)', x: TIMES, y: coefficients.map((c) => c.beta), colour: t.tab1, width: 2 },
            {
              name: '$\\gamma_t$ (latent noise)',
              x: TIMES,
              y: coefficients.map((c) => c.gamma),
              colour: t.tab2,
              width: 2,
            },
          ]),
          points([
            {
              name: 'at $t$',
              x: [time, time, time],
              y: [now.alpha, now.beta, now.gamma],
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Coefficients',
          x: { label: 'time $t$', limits: [0, 1] },
          y: { label: 'coefficient', limits: [0, 1.1] },
        },
      ),
    [coefficients, now, time, t],
  )

  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'noise $p_0$', x: XS, y: NOISE_DENSITY, colour: t.muted, width: 1.5, dash: 'dashed' },
            { name: 'data $p_1$', x: XS, y: dataDensity, colour: t.muted, width: 1.5 },
            { name: '$p_t$ at the chosen $t$', x: XS, y: here, colour: t.fg, width: 2.5 },
          ]),
        ],
        {
          figure: fig,
          title: `Density at $t = ${formatNumber(time)}$`,
          x: { label: '$x$', limits: [-3.5, 3.5] },
          y: { label: 'density', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [dataDensity, here, time, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Stochastic interpolants: one family of paths from noise to data"
      controls={
        <>
          <Select
            label="Path"
            width="auto"
            value={values.path}
            options={PATH_OPTIONS}
            onChange={(v) => set({ path: v })}
          />
          <NumberField
            label="Latent noise $a$"
            value={values.a}
            onChange={(v) => set({ a: v })}
            min={0}
            max={4}
            step={0.1}
            ladder={[0, 0.5, 1, 2]}
          />
          <Player controller={playback} stamp={(f) => `$t$ = ${formatNumber(FRAME_TIMES[f] ?? 0)}`} />
        </>
      }
      playback={playback}
      readouts={[
        { label: '$\\alpha_t$', value: formatNumber(now.alpha) },
        { label: '$\\beta_t$', value: formatNumber(now.beta) },
        { label: '$\\gamma_t$', value: formatNumber(now.gamma) },
        { label: 'noise variance $\\alpha_t^2 + \\gamma_t^2$', value: formatNumber(now.alpha ** 2 + now.gamma ** 2) },
      ]}
      caption="An interpolant joins a standard Gaussian draw $x_0$ ($t = 0$) to a draw $x_1$ from a two-mode mixture ($t = 1$) by $x_t = \alpha_t x_0 + \beta_t x_1 + \gamma_t z$, with $z$ a second standard Gaussian draw and $\gamma_t = \sqrt{a t (1 - t)}$. Top: the exact density $p_t(x)$ of $x_t$ over time and $x$ (darker is denser), with twelve paths for fixed draws of $x_0$, $x_1$ and $z$; play to watch $t$ run from noise to data, or drag the vertical line to choose $t$. Bottom left: the coefficients of the chosen path. Bottom right: the density at the chosen $t$ between the noise and the data. With $a = 0$ every path is deterministic given its endpoints; $a > 0$ adds noise that vanishes at both ends, spreading the middle densities and the paths. The variance-preserving path keeps the data's coefficient $\beta_t$ small until late in time, so its density changes fastest near $t = 1$."
    >
      {/* The density over time spans the width: a third of it left the colour bar most of the panel. */}
      <div className="flex flex-col gap-4">
        <ResponsiveChart
          aspect={720 / 280}
          narrowAspect={1.2}
          build={buildField}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={time}
              onChange={(v) => {
                pause()
                seek(Math.round(Math.min(Math.max(v, 0), 1) * (FRAMES - 1)))
              }}
              min={0}
              max={1}
              step={0.005}
              label="$t$"
            />
          }
        />
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={1.2} build={buildCoefficients} />
          <ResponsiveChart className="min-w-0" aspect={1.2} build={buildDensity} />
        </div>
      </div>
    </FigureFrame>
  )
}

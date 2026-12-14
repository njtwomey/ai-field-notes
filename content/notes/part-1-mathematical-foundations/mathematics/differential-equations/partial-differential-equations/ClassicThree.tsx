import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import palette from '@design/palette.json'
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
import { trapezoid } from 'omai-engine/numerics/quadrature'
import { item, linspace, toFlat } from 'omai-engine/tensor'

type Equation = 'heat' | 'wave' | 'laplace'
const MODES = 80
const WIDTH = 0.06
const D = 0.02
const X = toFlat(linspace(0, 1, 201))
const GRID = toFlat(linspace(0, 1, 51))
// The player runs t from 0 to T_END in FRAMES − 1 equal steps.
const T_END = 2
const FRAMES = 161
const timeAt = (f: number) => (f * T_END) / (FRAMES - 1)

const bump = (c: number) => (x: number) => Math.exp(-((x - c) ** 2) / (2 * WIDTH * WIDTH))

/** Sine-series coefficients bₙ = 2∫₀¹ g(x) sin(nπx) dx, by omai-engine's trapezoid rule on a fine grid. */
function sineCoefficients(g: (x: number) => number): number[] {
  const xs = toFlat(linspace(0, 1, 1001))
  const gs = xs.map(g)
  return Array.from({ length: MODES }, (_, k) => {
    const n = k + 1
    return (
      2 *
      item(
        trapezoid(
          xs.map((x, i) => gs[i] * Math.sin(n * Math.PI * x)),
          { x: xs },
        ),
      )
    )
  })
}

/** sinh(nπy)/sinh(nπ), written with decaying exponentials so large n cannot overflow. */
const sinhRatio = (n: number, y: number) =>
  (Math.exp(n * Math.PI * (y - 1)) - Math.exp(-n * Math.PI * (y + 1))) / (1 - Math.exp(-2 * n * Math.PI))

const EQUATIONS: { value: Equation; label: string }[] = [
  { value: 'heat', label: 'heat' },
  { value: 'wave', label: 'wave' },
  { value: 'laplace', label: 'Laplace' },
]

export function ClassicThree() {
  const tk = useTokens()
  const { values, set } = useParams({ equation: 'heat' as Equation, centre: 0.35 })
  const { centre, equation } = values
  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  // A new equation opens at t = 0; moving the bump keeps the time.
  useEffect(() => {
    pause()
    seek(0)
  }, [equation, pause, seek])
  const time = timeAt(playback.frame)
  const b = useMemo(() => sineCoefficients(bump(centre)), [centre])

  const initial = useMemo(() => X.map(bump(centre)), [centre])
  const profile = useMemo(() => {
    if (equation === 'laplace') return []
    return X.map((x) =>
      b.reduce((s, bn, k) => {
        const n = k + 1
        const w = n * Math.PI
        const factor = equation === 'heat' ? Math.exp(-D * w * w * time) : Math.cos(w * time)
        return s + bn * factor * Math.sin(w * x)
      }, 0),
    )
  }, [b, equation, time])

  const laplace = useMemo(() => {
    if (equation !== 'laplace') return null
    // Rows are y values (z[i][j] at (x[j], y[i])); the top edge y = 1 carries the bump.
    const z = GRID.map((y) =>
      GRID.map((x) => b.reduce((s, bn, k) => s + bn * Math.sin((k + 1) * Math.PI * x) * sinhRatio(k + 1, y), 0)),
    )
    return z
  }, [b, equation])

  const buildProfile = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'initial shape', x: X, y: initial, colour: tk.muted, dash: 'dashed' },
            {
              name: equation === 'heat' ? 'temperature $u(x, t)$' : 'displacement $u(x, t)$',
              x: X,
              y: profile,
              colour: tk.tab0,
            },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$u$', limits: [-1.1, 1.1] } },
      ),
    [initial, profile, equation, tk],
  )
  const buildLaplace = useCallback(
    (fig: Figure) =>
      cartesian(
        laplace === null
          ? []
          : [heatmap(laplace, { x: GRID, y: GRID, ramp: palette.sequential, range: [0, 1], label: '$u$' })],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$y$', limits: [0, 1] } },
      ),
    [laplace],
  )
  const setCentre = useCallback((v: number) => set({ centre: v }), [set])
  const handle = (
    <DraggableLine
      colour={tk.tab1}
      axis="x"
      value={centre}
      onChange={setCentre}
      min={0.1}
      max={0.9}
      step={0.01}
      label="bump"
    />
  )

  const area = profile.length ? profile.reduce((s, v) => s + v, 0) * (X[1] - X[0]) : 0
  const captions: Record<Equation, string> = {
    heat: 'Heat equation $u_t = D u_{xx}$ on $[0, 1]$ with the ends held at 0. The bump spreads out and flattens; sharp features vanish first. Nothing travels: the peak stays where it was and sinks.',
    wave: 'Wave equation $u_{tt} = u_{xx}$ on $[0, 1]$ with fixed ends and the string released from rest. The bump splits into two half-height copies that travel at speed 1, flip sign when they reflect off the ends, and recombine at $t = 2$. Nothing smooths.',
    laplace:
      'Laplace equation $u_{xx} + u_{yy} = 0$ on the unit square: the top edge holds the bump and the other edges are held at 0. There is no time; $u$ is the steady temperature. The bump fades smoothly into the interior, and every interior value is the average of its surroundings.',
  }

  return (
    <FigureFrame
      title="The heat, wave and Laplace equations"
      width="fill"
      height="auto"
      playback={equation === 'laplace' ? undefined : playback}
      controls={
        <>
          <Choice label="equation" value={equation} options={EQUATIONS} onChange={(v) => set({ equation: v })} />
          <NumberField label="bump position" value={centre} onChange={setCentre} min={0.1} max={0.9} step={0.01} />
          {equation !== 'laplace' && (
            <div className="w-full">
              <Player controller={playback} stamp={(f) => `$t$ = ${formatNumber(timeAt(f))}`} />
            </div>
          )}
        </>
      }
      readouts={
        equation === 'laplace'
          ? [{ label: '$u$ at the centre (0.5, 0.5)', value: formatNumber(laplace ? laplace[25][25] : 0) }]
          : [
              { label: 'max $u$', value: formatNumber(Math.max(...profile)) },
              { label: '$\\int u \\, dx$', value: formatNumber(area) },
            ]
      }
      caption={`${captions[equation]}${equation === 'laplace' ? '' : ' Play to run $t$ from 0 to 2.'} Drag the vertical line or use the slider to move the bump.`}
    >
      {equation === 'laplace' && laplace ? (
        <ResponsiveChart aspect={1.9} narrowAspect={1.1} build={buildLaplace} overlay={handle} />
      ) : (
        <ResponsiveChart aspect={2.4} narrowAspect={1.3} build={buildProfile} overlay={handle} />
      )}
    </FigureFrame>
  )
}

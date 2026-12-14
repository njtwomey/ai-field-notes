import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  onCircle,
  Player,
  ResponsiveChart,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { arc, circle, grid, tags, TAU, toDegrees, wrapPositive } from '../_shared/geometry'

const UNIT = circle(1)
const T = grid(0, TAU, 241)
const SIN = T.map(Math.sin)
const COS = T.map(Math.cos)
const VIEW: [number, number] = [-1.25, 1.25]
/** The frame whose angle on the grid T is nearest θ. */
const frameOf = (theta: number) => Math.round((Math.min(Math.max(theta, 0), TAU) / TAU) * (T.length - 1))

/**
 * The point at angle θ on the unit circle has coordinates (cos θ, sin θ). Left: the circle, with the two coordinates
 * drawn as segments. Right: the same two numbers as functions of θ over one turn.
 */
export function UnitCircleTrace() {
  // The player sweeps θ over one turn on the grid T; a drag seeks to the nearest grid angle.
  const playback = usePlayback(T.length, { fps: 60 })
  const theta = T[playback.frame] ?? 0
  const { pause, seek } = playback
  const goTo = useCallback(
    (v: number) => {
      pause()
      seek(frameOf(v))
    },
    [pause, seek],
  )
  const tokens = useTokens()
  const c = Math.cos(theta)
  const s = Math.sin(theta)
  const cosColour = tokens.tab0
  const sinColour = tokens.tab1

  const angleArc = useMemo(() => arc(0.25, 0, theta, 48), [theta])
  // The traced part of each graph, from 0 up to θ.
  const traced = useMemo(() => {
    const end = playback.frame + 1
    return { t: T.slice(0, end), sin: SIN.slice(0, end), cos: COS.slice(0, end) }
  }, [playback.frame])

  const buildCircle = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'unit circle', x: UNIT.x, y: UNIT.y, colour: tokens.muted },
            { name: 'angle θ', x: angleArc.x, y: angleArc.y, colour: tokens.fg, width: 1 },
            { name: 'radius', x: [0, c], y: [0, s], colour: tokens.fg, width: 1.5 },
            { name: 'cos θ', x: [0, c], y: [0, 0], colour: cosColour, width: 4 },
            { name: 'sin θ', x: [c, c], y: [0, s], colour: sinColour, width: 4 },
          ]),
          tags([[c, s]], ['(cos θ, sin θ)'], tokens.fg),
        ],
        {
          figure: fig,
          title: 'unit circle',
          aspect: 'equal',
          legend: false,
          x: { label: 'x', limits: VIEW },
          y: { label: 'y', limits: VIEW },
        },
      ),
    [angleArc, c, s, cosColour, sinColour, tokens],
  )

  const buildGraph = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { x: T, y: COS, colour: cosColour, width: 1 },
            { x: T, y: SIN, colour: sinColour, width: 1 },
            { name: 'cos θ', x: traced.t, y: traced.cos, colour: cosColour, width: 3 },
            { name: 'sin θ', x: traced.t, y: traced.sin, colour: sinColour, width: 3 },
          ]),
          points([{ name: 'values at θ', x: [theta, theta], y: [c, s], colour: tokens.fg, size: 8 }]),
        ],
        {
          figure: fig,
          title: 'the coordinates as functions of θ',
          x: { label: 'θ (rad)', limits: [0, TAU] },
          y: { label: 'value', limits: VIEW },
        },
      ),
    [traced, theta, c, s, cosColour, sinColour, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sine and cosine from the unit circle"
      playback={playback}
      caption="Play to sweep $\theta$ through one turn, or drag the point around the circle or the vertical line on the graph. The point at angle $\theta$ is $(\cos\theta, \sin\theta)$: the blue segment is its $x$ coordinate, $\cos\theta$, and the orange segment is its $y$ coordinate, $\sin\theta$. The graph plots the two coordinates against $\theta$ over one turn; the bold part is the stretch already swept. Cosine starts at 1 and sine at 0; sine reaches 1 a quarter turn later, at $\theta = \pi/2$, so the sine curve is the cosine curve shifted right by $\pi/2$. Each segment is a leg of a right triangle with hypotenuse 1, so $\cos^2\theta + \sin^2\theta = 1$ at every angle."
      controls={
        <div className="w-full">
          <Player controller={playback} stamp={(f) => `$\\theta$ = ${formatNumber(T[f] ?? 0)} rad`} />
        </div>
      }
      readouts={[
        { label: 'θ', value: `${formatNumber(theta)} rad = ${formatNumber(toDegrees(theta))}°` },
        { label: 'cos θ', value: formatNumber(c) },
        { label: 'sin θ', value: formatNumber(s) },
        { label: 'cos²θ + sin²θ', value: formatNumber(c * c + s * s) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildCircle}
          overlay={
            <DraggablePoints
              points={[[c, s]]}
              labels={['(cos θ, sin θ)']}
              colour={tokens.tab2}
              constrain={onCircle([0, 0], 1)}
              onChange={(pts) => {
                const p = pts[0]
                if (p !== undefined) goTo(wrapPositive(Math.atan2(p[1], p[0])))
              }}
            />
          }
        />
        <ResponsiveChart
          square
          build={buildGraph}
          overlay={
            <DraggableLine
              colour={tokens.tab2}
              axis="x"
              value={theta}
              onChange={goTo}
              min={0}
              max={TAU}
              step={TAU / (T.length - 1)}
              label="θ"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

import { useCallback, useEffect, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { rosenbrock as rosenbrockFunction } from 'omai-engine/datasets'
import { nelderMeadAlgorithm } from 'omai-engine/optim'
import { linspace, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, type Range, unionRange } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  Player,
  ResponsiveChart,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Vec = [number, number]

/** Rosenbrock's banana function: minimum 0 at (1, 1), at the end of a long curved valley. */
const ROSEN = rosenbrockFunction()
const rosenbrock = ([x, y]: readonly number[]) => (1 - x) ** 2 + 100 * (y - x * x) ** 2
const X_RANGE: Vec = [-2, 2]
const Y_RANGE: Vec = [-1, 3]
const GRID = 81
const ITERATIONS = 200
/** Floor for f on a log axis once the simplex has converged to machine precision. */
const FLOOR = 1e-14

/**
 * The engine's Nelder–Mead (standard coefficients: reflection 1, expansion 2, contraction ½, shrink ½) from the simplex
 * with sides `size` along the axes, for ITERATIONS moves with no stopping tolerance. Each entry is the simplex after a
 * move (best vertex first) and the move.
 */
function nelderMead(start: Vec, size: number) {
  const alg = nelderMeadAlgorithm(ROSEN.f, start, {
    initialSimplex: [start, [start[0] + size, start[1]], [start[0], start[1] + size]],
    xatol: 0,
    fatol: 0,
    maxEvaluations: 100 * ITERATIONS,
  })
  return Array.from(iterate(alg, { maxSteps: ITERATIONS }), ({ state }) => ({
    simplex: state.simplex.map((v): Vec => [v[0], v[1]]),
    move: state.operation === 'initial' ? 'start' : state.operation,
  }))
}

const clamp = (v: number, [lo, hi]: Vec) => Math.round(Math.min(Math.max(v, lo), hi) * 100) / 100

/** A range that covers every range shown so far and never shrinks, so the axes hold still while the controls move. */
function useHeld(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** The whole decades around the positive values, for a log axis. */
function decades(values: readonly number[]): Range {
  const [lo, hi] = extentOf(values.filter((v) => v > 0)) ?? [0.1, 1]
  return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
}

export function NelderMeadExplorer() {
  const tokens = useTokens()
  const [start, setStart] = useState<Vec>([-1.2, 1])

  const surface = useMemo(() => {
    const x = toFlat(linspace(X_RANGE[0], X_RANGE[1], GRID))
    const y = toFlat(linspace(Y_RANGE[0], Y_RANGE[1], GRID))
    const z = y.map((yv) => x.map((xv) => Math.log10(rosenbrock([xv, yv]) + 0.1)))
    return heatmap(z, { x, y, ramp: palette.sequential, label: 'log₁₀(f + 0.1)' })
  }, [])

  const history = useMemo(() => nelderMead(start, 0.4), [start])
  const last = history.length - 1
  const playback = usePlayback(history.length, { fps: 60 })
  const { pause, seek } = playback
  // A new start opens at iteration 0.
  useEffect(() => {
    pause()
    seek(0)
  }, [history, pause, seek])
  const iteration = Math.min(playback.frame, last)
  const bestPath = useMemo(() => history.map((h) => h.simplex[0]), [history])
  const current = history[iteration]

  const buildPlane = useCallback(
    (fig: Figure) => {
      const trail = bestPath.slice(0, iteration + 1)
      const s = current.simplex
      return cartesian(
        [
          surface,
          lines([
            { name: 'best vertex so far', x: trail.map((p) => p[0]), y: trail.map((p) => p[1]), colour: tokens.tab1 },
            {
              name: 'simplex',
              x: [...s.map((p) => p[0]), s[0][0]],
              y: [...s.map((p) => p[1]), s[0][1]],
              colour: tokens.tab2,
              markers: true,
            },
          ]),
          points([{ name: 'minimum', x: [1], y: [1], colour: tokens.fg }]),
        ],
        { figure: fig, x: { label: 'x', limits: X_RANGE }, y: { label: 'y', limits: Y_RANGE } },
      )
    },
    [surface, bestPath, current, iteration, tokens],
  )

  const values = useMemo(() => bestPath.map((p) => Math.max(rosenbrock(p), FLOOR)), [bestPath])
  const kRange = useHeld([0, Math.max(1, last)])
  const fRange = useHeld(decades(values))
  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'best f', x: values.map((_, k) => k), y: values, colour: tokens.tab1 }])], {
        figure: fig,
        x: { label: 'iteration', limits: kRange },
        y: { label: 'best f', scale: 'log', limits: fRange },
      }),
    [values, kRange, fRange, tokens],
  )

  const best = bestPath[iteration]
  const setIteration = (v: number) => {
    pause()
    seek(Math.round(v))
  }
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Nelder–Mead on the Rosenbrock function"
      caption="Left: $\log_{10}(f + 0.1)$ for $f(x, y) = (1 - x)^2 + 100(y - x^2)^2$, the simplex at the chosen iteration, and the path of its best vertex. Drag the start point; the first simplex has sides 0.4 along the axes. Right: the best function value per iteration on a log scale; play to replay the run, or drag the vertical line. Watch the simplex stretch along the valley with expansions and shrink across it with contractions."
      playback={playback}
      controls={
        <div className="w-full">
          <Player controller={playback} stamp={(f) => `iteration ${f} of ${last}`} />
        </div>
      }
      readouts={[
        { label: 'move', value: current.move },
        { label: 'best vertex', value: `(${formatNumber(best[0])}, ${formatNumber(best[1])})` },
        { label: 'best f', value: formatNumber(rosenbrock(best)) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.05}
          build={buildPlane}
          overlay={
            <DraggablePoints
              points={[start]}
              onChange={(pts) => {
                const p = pts[0]
                if (p) setStart([clamp(p[0], X_RANGE), clamp(p[1], Y_RANGE)])
              }}
              colour={tokens.tab0}
              labels={['start']}
            />
          }
        />
        <ResponsiveChart
          aspect={1.05}
          build={buildCurve}
          overlay={
            <DraggableLine
              colour={tokens.tab0}
              axis="x"
              value={iteration}
              onChange={setIteration}
              min={0}
              max={last}
              step={1}
              label="iteration"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

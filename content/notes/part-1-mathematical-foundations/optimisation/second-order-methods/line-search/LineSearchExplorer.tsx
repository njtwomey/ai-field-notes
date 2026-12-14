import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { rosenbrock, type TestFunction } from 'omai-engine/datasets'
import {
  backtracking,
  gradientDescentAlgorithm,
  type GradientDescentState,
  type LineSearch,
  strongWolfe,
} from 'omai-engine/optim'
import { tensor, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, heatmap, type Layer, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Surface = { x: number[]; y: number[]; z: number[][] }

/** The function at many points at once: `points` is a list of (x₀, x₁), evaluated as one [n, 2] batch. */
const valuesAt = (fn: TestFunction, points: number[][]) => toFlat(fn.f(tensor(points)))

function surfaceOf(fn: TestFunction, [x0, y0]: number[], [x1, y1]: number[], n = 80): Surface {
  const x = Array.from({ length: n }, (_, i) => x0 + ((x1 - x0) * i) / (n - 1))
  const y = Array.from({ length: n }, (_, i) => y0 + ((y1 - y0) * i) / (n - 1))
  const values = valuesAt(
    fn,
    y.flatMap((yi) => x.map((xj) => [xj, yi])),
  )
  const z = y.map((_, i) => values.slice(i * n, (i + 1) * n).map((v) => Math.log10(1 + v)))
  return { x, y, z }
}

const ROSEN = rosenbrock()
// The plotted box and the start of the classic Rosenbrock problem (the engine's own box is [−2, 2]²).
const LO = [-2, -2]
const HI = [3, 3]
const START = [-1.2, 1]
const STEPS = 150
const SEARCHES: Record<'backtracking' | 'strong-wolfe', LineSearch> = {
  backtracking: backtracking({ interpolation: 'halving' }),
  'strong-wolfe': strongWolfe(),
}
/** A line search whose every first trial is α₀ (the engine's default starts from twice the last accepted step). */
const startingAt =
  (search: LineSearch, alpha0: number): LineSearch =>
  (phi, start) =>
    search(phi, { ...start, alpha: alpha0 })

const clip = (v: number, a: readonly number[]) => Math.min(Math.max(v, a[0]), a[a.length - 1])

type Kind = 'backtracking' | 'strong-wolfe'
const KINDS: { value: Kind; label: string }[] = [
  { value: 'backtracking', label: 'Backtracking (Armijo)' },
  { value: 'strong-wolfe', label: 'Strong Wolfe' },
]

export function LineSearchExplorer() {
  const tokens = useTokens()
  const { values: state, set } = useParams({ kind: 'backtracking' as Kind, alpha0: 0.05 })
  const { kind, alpha0 } = state

  const surface = useMemo(() => {
    const s = surfaceOf(ROSEN, LO, HI)
    return {
      x: s.x,
      y: s.y,
      layer: heatmap(s.z, { x: s.x, y: s.y, ramp: palette.sequential, label: '$\\log_{10}(1 + f)$' }),
    }
  }, [])

  // Every state of the run, from the start: x, f(x), the gradient and the step's line search.
  const states = useMemo((): GradientDescentState[] => {
    const alg = gradientDescentAlgorithm(ROSEN.f, START, {
      lineSearch: startingAt(SEARCHES[kind], alpha0),
      gradTol: 0,
    })
    return Array.from(iterate(alg, { maxSteps: STEPS }), (item) => item.state)
  }, [kind, alpha0])

  const totalSteps = states.length
  const playback = usePlayback(totalSteps, { fps: 60 })
  const { pause, seek } = playback

  // A new run (rule or alpha0 changed) opens at iteration 0.
  useEffect(() => {
    pause()
    seek(0)
  }, [states, pause, seek])
  const currentStep = Math.min(playback.frame, totalSteps - 1)
  const currentState = states[currentStep]
  const previousState = currentStep > 0 ? states[currentStep - 1] : null

  const path = useMemo(() => ({ xs: states.map((s) => s.x[0]), ys: states.map((s) => s.x[1]) }), [states])

  const soFar = useMemo(
    () => ({
      x: path.xs.slice(0, currentStep + 1).map((v) => clip(v, surface.x)),
      y: path.ys.slice(0, currentStep + 1).map((v) => clip(v, surface.y)),
    }),
    [path, currentStep, surface],
  )

  const minimaXY = useMemo(
    () => ({
      x: ROSEN.minimizers.map((m) => m[0]),
      y: ROSEN.minimizers.map((m) => m[1]),
    }),
    [],
  )

  // The trial points x − α∇f of the current step's line search, in the plane.
  const trialPoints = useMemo(() => {
    const ls = currentState.lineSearch
    if (!ls || !previousState) return null
    const [px, py] = previousState.x
    const [gx, gy] = previousState.grad
    return { x: ls.trials.map((q) => px - q.alpha * gx), y: ls.trials.map((q) => py - q.alpha * gy) }
  }, [currentState, previousState])

  const profile = useMemo(() => {
    const ls = currentState.lineSearch
    if (!ls || !previousState) return null
    const [px, py] = previousState.x
    const [gx, gy] = previousState.grad
    // φ′(0) along the negative gradient is −‖∇f‖².
    const initialSlope = -(gx * gx + gy * gy)
    const alphaMax = Math.max(0.01, ...ls.trials.map((q) => q.alpha)) * 1.2
    const alphas = Array.from({ length: 120 }, (_, i) => (alphaMax * i) / 119)
    return {
      alphas,
      phi: valuesAt(
        ROSEN,
        alphas.map((a) => [px - a * gx, py - a * gy]),
      ),
      armijo: alphas.map((a) => previousState.value + 1e-4 * a * initialSlope),
      trials: { x: ls.trials.map((q) => q.alpha), y: ls.trials.map((q) => q.value) },
      accepted: { x: [ls.alpha], y: [ls.value] },
    }
  }, [currentState, previousState])

  const buildSurface = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [
        surface.layer,
        points([{ name: 'minimum', x: minimaXY.x, y: minimaXY.y, colour: tokens.fg }]),
        lines([{ name: 'path', x: soFar.x, y: soFar.y, colour: tokens.tab1, markers: true }]),
      ]
      if (trialPoints) layers.push(points([{ name: 'trials', ...trialPoints, colour: tokens.tab2 }]))
      layers.push(
        points([
          {
            name: 'current',
            x: [clip(path.xs[currentStep], surface.x)],
            y: [clip(path.ys[currentStep], surface.y)],
            colour: tokens.tab1,
            size: 8,
          },
        ]),
      )
      return cartesian(layers, {
        figure: fig,
        title: 'Surface & descent path',
        aspect: 'equal',
        x: { label: 'x₀', limits: [surface.x[0], surface.x[surface.x.length - 1]] },
        y: { label: 'x₁', limits: [surface.y[0], surface.y[surface.y.length - 1]] },
      })
    },
    [surface, minimaXY, soFar, trialPoints, path, currentStep, tokens],
  )

  const buildProfile = useCallback(
    (fig: Figure) =>
      cartesian(
        profile
          ? [
              lines([
                { name: 'φ(α)', x: profile.alphas, y: profile.phi, colour: tokens.tab0 },
                {
                  name: 'Armijo decrease line',
                  x: profile.alphas,
                  y: profile.armijo,
                  colour: tokens.tab3,
                  dash: 'dashed',
                },
              ]),
              points([
                { name: 'trials', ...profile.trials, colour: tokens.tab2 },
                { name: 'accepted α', ...profile.accepted, colour: tokens.fg, size: 8 },
              ]),
            ]
          : [points([{ name: 'start', x: [0], y: [currentState.value], colour: tokens.fg }])],
        {
          figure: fig,
          title: 'Line search $\\phi(\\alpha)$ & Armijo line',
          x: { label: 'step length α' },
          y: { label: 'f(x − α∇f)' },
        },
      ),
    [profile, currentState, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Line search trials along descent direction"
      purpose="Visualize step acceptance and rejection along the negative gradient under the Armijo sufficient-decrease and Wolfe curvature conditions."
      caption="Left: the Rosenbrock surface with the trial points of the current line search (green dots) along the negative gradient and the path up to the current iteration (orange). Press play to step through the iterations. Right: the one-dimensional slice $\phi(\alpha) = f(x - \alpha \nabla f)$ with the Armijo sufficient-decrease line, the trial steps (green) and the accepted step (ink)."
      playback={playback}
      controls={
        <>
          <Select
            width="auto"
            label="Line search rule"
            value={kind}
            options={KINDS}
            onChange={(v) => set({ kind: v })}
          />
          <NumberField
            label="Initial trial step α₀"
            value={alpha0}
            onChange={(v) => set({ alpha0: v })}
            min={0.005}
            max={0.2}
            step={0.005}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `iteration ${f}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'step', value: `${currentStep} / ${totalSteps - 1}` },
        { label: 'f(x)', value: formatNumber(currentState.value) },
        {
          label: 'accepted α',
          value: currentState.lineSearch ? formatNumber(currentState.lineSearch.alpha) : '—',
        },
        { label: 'trials', value: currentState.lineSearch?.trials.length ?? 0 },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1} build={buildSurface} />
        <ResponsiveChart aspect={1} build={buildProfile} />
      </div>
    </FigureFrame>
  )
}

import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useSettled,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { meanSquaredError } from 'omai-engine/metrics'
import { polyfit, polyval } from 'omai-engine/numerics/polynomial'
import { Generator, keyFromPath, type Key } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'

const DEGREE = 12
const TEST = 2000
const NOISE = 0.2
const SIGMAS = [0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.4, 0.5]
const GRID = Array.from(toFlat(linspace(-1, 1, 201)))
const TRUE = (x: number) => Math.sin(Math.PI * x)
const TRUTH = GRID.map(TRUE)
const CLIP = 3

const fmt = (v: number) => formatNumber(Number(v.toPrecision(3)))

/** n points with x uniform on [−1, 1] (sorted) and y = sin(πx) + ε, ε ~ N(0, NOISE²). */
function draw(key: Key, n: number) {
  const g = new Generator(key)
  const x = Array.from(g.uniform([n], -1, 1).data).sort((a, b) => a - b)
  const e = g.normal([n], 0, NOISE).data
  return { x, y: x.map((v, i) => TRUE(v) + e[i]) }
}

/**
 * A degree-12 polynomial fitted by least squares to K noisy copies of each of n points, the inputs jittered by noise of
 * standard deviation σ, against the fit to the clean points and the true error at each σ.
 */
export function NoisyInputFits() {
  const { values: state, set } = useParams({ sigma: 0.1, copies: 50, n: 15, seed: 1 })
  const { copies, n, seed } = state

  const base = useMemo(() => {
    const train = draw(keyFromPath(0, 'noise-injection', seed, 'train'), n)
    const test = draw(keyFromPath(0, 'noise-injection', 'test'), TEST)
    return { x: train.x, y: train.y, test }
  }, [n, seed])

  /**
   * Fit on K copies of each point with inputs x + σz, a degree-12 least-squares polynomial; the same draws z serve
   * every σ. Returns the fit's predictions at given inputs.
   */
  const fitAt = useMemo(() => {
    const centres = Array.from({ length: copies * n }, (_, i) => base.x[i % n])
    const targets = Array.from({ length: copies * n }, (_, i) => base.y[i % n])
    const z = new Generator(keyFromPath(0, 'noise-injection', seed, 'jitter')).normal([copies * n]).data
    return (sigma: number) => {
      const xs = sigma === 0 ? centres : centres.map((c, i) => c + sigma * z[i])
      const coef = polyfit(xs, targets, DEGREE)
      return (at: readonly number[]) => toFlat(polyval(at, coef))
    }
  }, [base, copies, n, seed])

  // The sweep over the σ grid reruns once the controls come to rest.
  const inputs = useMemo(() => ({ fitAt, base }), [fitAt, base])
  const settled = useSettled(inputs)
  const errors = useMemo(
    () =>
      SIGMAS.map(
        (sigma) => meanSquaredError(settled.base.test.y, settled.fitAt(sigma)(settled.base.test.x)).estimate.value,
      ),
    [settled],
  )
  const stale = settled !== inputs
  const curves = useMemo(() => {
    const clip = (v: ArrayLike<number>) => Array.from(v, (u) => Math.max(-CLIP, Math.min(CLIP, u)))
    const clean = fitAt(0)
    const noisy = fitAt(state.sigma)
    return {
      clean: clip(clean(GRID)),
      noisy: clip(noisy(GRID)),
      error: meanSquaredError(base.test.y, noisy(base.test.x)).estimate.value,
    }
  }, [fitAt, state.sigma, base])

  const bestIndex = errors.reduce((b, v, i) => (v < errors[b] ? i : b), 0)
  const t = useTokens()
  const buildFits = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'training points', x: base.x, y: base.y, colour: t.muted }]),
          lines([
            { name: 'true curve', x: GRID, y: TRUTH, colour: t.fg, width: 2, dash: 'dashed' },
            { name: 'clean fit', x: GRID, y: curves.clean, colour: t.tab1, width: 2 },
            { name: `jittered fit, $\\sigma = ${state.sigma}$`, x: GRID, y: curves.noisy, colour: t.tab0, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [-1, 1] }, y: { label: '$y$', limits: [-CLIP, CLIP] } },
      ),
    [base, curves, state.sigma, t],
  )
  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'true error',
              x: SIGMAS,
              y: errors,
              colour: t.fg,
              width: 2,
              markers: true,
              opacity: stale ? 0.4 : 1,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'input noise $\\sigma$', limits: [0, 0.5] },
          y: { label: 'true error', scale: 'log' },
        },
      ),
    [errors, stale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Jittered inputs smooth a polynomial fit"
      caption={`Left: $n$ points (grey) from $y = \\sin(\\pi x) + \\varepsilon$ with noise of standard deviation ${NOISE}, the true curve (ink, dashed), a degree-${DEGREE} polynomial fitted by least squares to the clean points (orange), and the same polynomial fitted to $K$ copies of each point with its input jittered by Gaussian noise of standard deviation $\\sigma$ (blue). Right: the true error (on ${TEST} fresh points) of the jittered fit against $\\sigma$; drag the handle to change $\\sigma$. Without jitter the polynomial oscillates between the points; a little jitter penalises its slope and smooths it, and too much flattens the signal. Values are clipped to $[-${CLIP}, ${CLIP}]$.`}
      controls={
        <>
          <NumberField
            label="input noise $\sigma$"
            value={state.sigma}
            onChange={(v) => set({ sigma: v })}
            min={0}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="noisy copies $K$ per point"
            value={state.copies}
            onChange={(v) => set({ copies: v })}
            min={1}
            max={500}
            integer
            ladder={[1, 10, 50, 200]}
          />
          <NumberField
            label="training points $n$"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={14}
            max={200}
            integer
            ladder={[15, 30, 100]}
          />
          <NumberField
            label="data set (seed)"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            ladder={[1, 2, 3]}
          />
        </>
      }
      readouts={[
        { label: 'true error, clean fit', value: fmt(errors[0]) },
        { label: 'true error at $\\sigma$', value: fmt(curves.error) },
        { label: 'best $\\sigma$ on the grid', value: `${SIGMAS[bestIndex]} (error ${fmt(errors[bestIndex])})` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildFits} />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildErrors}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={state.sigma}
              onChange={(v) =>
                set({ sigma: Number(Math.max(0, Math.min(0.5, Math.round(v / 0.01) * 0.01)).toFixed(2)) })
              }
              min={0}
              max={0.5}
              step={0.01}
              label="σ"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

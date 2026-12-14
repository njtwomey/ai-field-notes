import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { beta } from 'omai-engine/dists'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const XS = toFlat(linspace(0, 6, 121))
const TEST = 3000
const mean = (x: number) => Math.sin(x) + 0.3 * x
const noise = (x: number) => 0.15 + 0.12 * x
const COV = toFlat(linspace(0.5, 1, 301))

/**
 * Split conformal prediction with the absolute residual score. The regressor is the true mean function (a stand-in
 * for any fitted model); noise grows with x. The interval is f(x) ± q̂, where q̂ is the ⌈(n + 1)(1 − α)⌉-th smallest
 * calibration residual. The right chart is the Beta(n + 1 − l, l) law of the coverage given the calibration set.
 */
export function ConformalCoverage() {
  const { values: state, set } = useParams({ alpha: 0.1, n: 100, seed: 1 })

  const test = useMemo(() => {
    const g = new Generator(999)
    return Array.from({ length: TEST }, () => {
      const x = 6 * item(g.uniform([]))
      return { x, y: mean(x) + noise(x) * item(g.normal([])) }
    })
  }, [])

  const r = useMemo(() => {
    const g = new Generator(keyFromPath(0, state.seed))
    const scores: number[] = []
    for (let i = 0; i < state.n; i++) {
      const x = 6 * item(g.uniform([]))
      scores.push(Math.abs(noise(x) * item(g.normal([]))))
    }
    scores.sort((a, b) => a - b)
    const k = Math.ceil((state.n + 1) * (1 - state.alpha))
    const q = k > state.n ? Infinity : scores[k - 1]
    const inside = (p: { x: number; y: number }) => Math.abs(p.y - mean(p.x)) <= q
    const low = test.filter((p) => p.x < 2)
    const high = test.filter((p) => p.x >= 4)
    const l = Math.floor((state.n + 1) * state.alpha)
    // Beta(n + 1 − l, l) density of the conditional coverage; undefined when l = 0 (the interval is infinite).
    const density = l > 0 ? toFlat(beta(state.n + 1 - l, l).prob(COV)) : COV.map(() => 0)
    return {
      q,
      k,
      l,
      coverage: test.filter(inside).length / TEST,
      coverLow: low.filter(inside).length / low.length,
      coverHigh: high.filter(inside).length / high.length,
      density: density.map((d) => (Number.isFinite(d) ? d : 0)),
    }
  }, [state.alpha, state.n, state.seed, test])

  const halfWidth = Number.isFinite(r.q) ? r.q : 10
  const top = Math.max(...r.density, 1) * 1.1

  const t = useTokens()
  const buildIntervals = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'test points',
              x: test.slice(0, 600).map((p) => p.x),
              y: test.slice(0, 600).map((p) => p.y),
              colour: t.muted,
              opacity: 0.7,
            },
          ]),
          lines([
            { name: 'model $f(x)$', x: XS, y: XS.map(mean), colour: t.fg, width: 2 },
            { name: 'upper $f(x) + \\hat{q}$', x: XS, y: XS.map((x) => mean(x) + halfWidth), colour: t.tab0, width: 2 },
            { name: 'lower $f(x) - \\hat{q}$', x: XS, y: XS.map((x) => mean(x) - halfWidth), colour: t.tab0, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 6] }, y: { label: '$y$', limits: [-2.5, 4.5] } },
      ),
    [test, halfWidth, t],
  )
  const buildLaw = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$\\mathrm{Beta}(n + 1 - l, l)$', x: COV, y: r.density, colour: t.tab1, width: 2, area: true },
            {
              name: 'target $1 - \\alpha$',
              x: [1 - state.alpha, 1 - state.alpha],
              y: [0, top],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
          points([{ name: 'this calibration set', x: [r.coverage], y: [0], colour: t.fg }]),
        ],
        {
          figure: fig,
          x: { label: 'coverage given the calibration set', limits: [0.5, 1] },
          y: { label: 'density', limits: [0, top] },
        },
      ),
    [r, state.alpha, top, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Split conformal intervals and their coverage"
      caption="Left: test points (grey) and the conformal interval $f(x) \pm \hat{q}$ (blue), where $\hat{q}$ is the $\lceil (n + 1)(1 - \alpha) \rceil$-th smallest absolute residual on $n$ calibration points. Right: the distribution of the coverage you get for a random calibration set, $\mathrm{Beta}(n + 1 - l, l)$ with $l = \lfloor (n + 1)\alpha \rfloor$ (orange); the dashed line is the target $1 - \alpha$ and the ink dot the coverage of this calibration set on 3000 test points. Change the seed to redraw the calibration set. Coverage holds on average over $x$ but not in each region: the noise grows with $x$."
      controls={
        <>
          <NumberField
            label="miscoverage $\alpha$"
            value={state.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.02}
            max={0.3}
            step={0.01}
          />
          <NumberField
            label="calibration points $n$"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={2000}
            step={10}
            integer
          />
          <NumberField
            label="calibration seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'q̂', value: Number.isFinite(r.q) ? formatNumber(r.q) : '∞' },
        { label: 'rank used', value: `${r.k} of ${state.n}` },
        { label: 'test coverage', value: formatNumber(r.coverage) },
        { label: 'coverage, x < 2', value: formatNumber(r.coverLow) },
        { label: 'coverage, x ≥ 4', value: formatNumber(r.coverHigh) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildIntervals} />
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildLaw} />
      </div>
    </FigureFrame>
  )
}

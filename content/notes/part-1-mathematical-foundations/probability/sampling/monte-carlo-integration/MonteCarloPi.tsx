import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

const MAX_SHOWN = 1500
const SIGMA = 4 * Math.sqrt((Math.PI / 4) * (1 - Math.PI / 4))
const ARC = toFlat(linspace(0, Math.PI / 2, 90))
const CHECKPOINTS = 160

/**
 * Estimate π as 4 × the fraction of uniform points in the unit square that fall inside the quarter disc. The right
 * panel shows the running estimate against log10(n), inside the band π ± 1.96 σ/√n that the central limit theorem
 * predicts.
 */
export function MonteCarloPi() {
  const tk = useTokens()
  const { values: state, set } = useParams({ logN: 3, seed: 1 })

  const r = useMemo(() => {
    const n = Math.round(10 ** state.logN)
    const g = new Generator(keyFromPath(0, state.seed))
    const px: number[] = []
    const py: number[] = []
    const inside: number[] = []
    const tx: number[] = []
    const ty: number[] = []
    const marks = new Set(toFlat(linspace(0, state.logN, CHECKPOINTS)).map((l) => Math.round(10 ** l)))
    let hits = 0
    for (let i = 1; i <= n; i++) {
      const x = item(g.uniform([]))
      const y = item(g.uniform([]))
      const hit = x * x + y * y <= 1
      if (hit) hits++
      if (i <= MAX_SHOWN) {
        px.push(x)
        py.push(y)
        inside.push(hit ? 0 : 1)
      }
      if (marks.has(i)) {
        tx.push(Math.log10(i))
        ty.push((4 * hits) / i)
      }
    }
    const estimate = (4 * hits) / n
    const p = hits / n
    const se = (4 * Math.sqrt(p * (1 - p))) / Math.sqrt(n)
    return { n, px, py, inside, tx, ty, estimate, se }
  }, [state.logN, state.seed])

  const running = useMemo(() => {
    const band = toFlat(linspace(0, state.logN, 120))
    const half = band.map((l) => (1.96 * SIGMA) / Math.sqrt(10 ** l))
    return { band, upper: band.map((_, i) => Math.PI + half[i]), lower: band.map((_, i) => Math.PI - half[i]) }
  }, [state.logN])
  const logRange = useHeldRange(niceRange([0, state.logN]))

  const buildSquare = useCallback(
    (fig: Figure) => {
      // One point set per class, each in its own colour and marker.
      const pick = (k: number) => ({
        x: r.px.filter((_, i) => r.inside[i] === k),
        y: r.py.filter((_, i) => r.inside[i] === k),
      })
      return cartesian(
        [
          points(
            [
              { name: 'inside the quarter disc', ...pick(0), colour: tk.tab0, symbol: 'circle', size: 4 },
              { name: 'outside', ...pick(1), colour: tk.tab1, symbol: 'rect', size: 4 },
            ].filter((p) => p.x.length > 0),
          ),
          lines([{ name: 'x² + y² = 1', x: ARC.map(Math.cos), y: ARC.map(Math.sin), colour: tk.fg }]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x', limits: [0, 1] }, y: { label: 'y', limits: [0, 1] } },
      )
    },
    [r, tk],
  )

  const buildRunning = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'running estimate', x: r.tx, y: r.ty, colour: tk.tab0 },
            { name: 'π', x: [0, state.logN], y: [Math.PI, Math.PI], colour: tk.fg, dash: 'dashed' },
            { name: 'π ± 1.96 σ/√n', x: running.band, y: running.upper, colour: tk.muted, width: 1 },
            { name: 'π − 1.96 σ/√n', x: running.band, y: running.lower, colour: tk.muted, width: 1 },
          ]),
        ],
        { figure: fig, x: { label: 'log₁₀ n', limits: logRange }, y: { label: 'estimate of π', limits: [2.4, 3.9] } },
      ),
    [r, running, state.logN, logRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Estimating π by Monte Carlo"
      caption={`Points are uniform on the unit square; 4 × the fraction inside the quarter disc estimates π. The left panel shows at most ${MAX_SHOWN} of the points. The right panel follows the estimate as samples accumulate, against log₁₀ n. The grey band is π ± 1.96 σ/√n with σ = 1.642: each tenfold increase in n narrows it by √10 ≈ 3.2, whatever the seed.`}
      controls={
        <>
          <NumberField
            label="log₁₀ of sample size n"
            value={state.logN}
            onChange={(logN) => set({ logN })}
            min={1}
            max={5}
            step={0.25}
          />
          <NumberField
            label="random seed"
            value={state.seed}
            onChange={(seed) => set({ seed })}
            min={1}
            max={30}
            integer
          />
        </>
      }
      readouts={[
        { label: 'n', value: r.n.toLocaleString('en-GB') },
        { label: 'estimate', value: formatNumber(r.estimate) },
        { label: 'error', value: formatNumber(r.estimate - Math.PI) },
        { label: 'standard error', value: formatNumber(r.se) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart square build={buildSquare} />
        <ResponsiveChart aspect={1.15} build={buildRunning} />
      </div>
    </FigureFrame>
  )
}

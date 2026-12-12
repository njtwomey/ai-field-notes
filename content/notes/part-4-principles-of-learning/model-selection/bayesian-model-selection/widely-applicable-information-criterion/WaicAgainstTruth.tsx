import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, padRange, type Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useTokens } from 'omai-render/react'
import { psisLoo, waic } from 'omai-engine/probprog'
import { drawData, fmt, logLikDraws, polynomialEvidence, trueElpd } from '../_shared/blr'

const DEGREES = Array.from({ length: 10 }, (_, d) => d)

/** The value once it has stopped changing for `ms` milliseconds: heavy work runs once a control is released. */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** A range that only grows while `key` stays the same, and starts again from `fit` when it changes. */
function useHeldRange(fit: readonly [number, number], key: string): [number, number] {
  const [held, setHeld] = useState({ key, range: [fit[0], fit[1]] as [number, number] })
  const next: [number, number] =
    held.key === key ? [Math.min(held.range[0], fit[0]), Math.max(held.range[1], fit[1])] : [fit[0], fit[1]]
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/**
 * WAIC and PSIS-LOO from posterior draws of Bayesian polynomial regressions, beside the lppd they correct and the elpd
 * measured on a large fresh sample; and the effective numbers of parameters beside the coefficient count.
 */
export function WaicAgainstTruth() {
  const tk = useTokens()
  const [n, setN] = useState(30)
  const [noise, setNoise] = useState(0.3)
  const [alpha, setAlpha] = useState(1)
  const [draws, setDraws] = useState(1000)
  const [seed, setSeed] = useState(1)
  const [degree, setDegree] = useState(3)
  const latest = useMemo(() => ({ n, noise, alpha, draws, seed }), [n, noise, alpha, draws, seed])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const rows = useMemo(() => {
    const { n, noise, alpha, draws, seed } = settled
    const data = drawData(`waic/${seed}`, n, noise)
    const fresh = drawData('waic/fresh', 2000, noise)
    const beta = 1 / (noise * noise)
    return DEGREES.map((d) => {
      const { X, map, ev } = polynomialEvidence(data.x, data.y, d, alpha, beta)
      const L = logLikDraws(ev, X, data.y, draws, `waic/draws/${seed}/${d}`)
      const w = waic(L)
      const loo = psisLoo(L)
      // ArviZ's reliability threshold min(1 - 1/log10 S, 0.7), the one psisLoo applies by default.
      const threshold = Math.min(1 - 1 / Math.log10(draws), 0.7)
      return {
        lppd: w.lppd,
        waic: w.elpd,
        loo: loo.elpd,
        se: w.se,
        pWaic: w.p,
        pLoo: loo.p,
        gamma: ev.gamma,
        bad: Array.from(loo.paretoK ?? []).filter((kh) => !(kh <= threshold)).length,
        truth: trueElpd(ev, map(fresh.x), fresh.y, n),
      }
    })
  }, [settled])
  const pick = useCallback(
    (k: 'lppd' | 'waic' | 'loo' | 'truth' | 'pWaic' | 'pLoo' | 'gamma') => rows.map((r) => r[k]),
    [rows],
  )
  const d = Math.max(0, Math.min(9, degree))
  const r = rows[d]
  const key = `${settled.n}/${settled.noise}/${settled.alpha}/${settled.seed}`
  const elpdRange = useHeldRange(
    padRange(extentOf([...pick('lppd'), ...pick('waic'), ...pick('loo'), ...pick('truth')]) ?? [-1, 1], 0.05),
    key,
  )
  const pTop = Math.max(...pick('pWaic'), ...pick('pLoo'), ...pick('gamma'), 10)
  const pRange = useHeldRange([0, pTop * 1.05], `p/${key}`)
  const buildElpd = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      return cartesian(
        [
          lines([
            { name: 'lppd (no correction)', x: DEGREES, y: pick('lppd'), colour: tk.tab0, opacity },
            { name: 'WAIC', x: DEGREES, y: pick('waic'), colour: tk.tab1, opacity },
            { name: 'PSIS-LOO', x: DEGREES, y: pick('loo'), colour: tk.tab2, opacity },
            { name: 'truth (fresh data)', x: DEGREES, y: pick('truth'), colour: tk.fg, dash: 'dashed', opacity },
          ]),
        ],
        {
          figure: fig,
          title: 'estimates of the elpd',
          x: { label: 'polynomial degree', limits: [-0.3, 9.3] },
          y: { label: 'elpd (nats, higher is better)', limits: elpdRange },
        },
      )
    },
    [pick, elpdRange, stale, tk],
  )
  const buildP = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      return cartesian(
        [
          lines([
            { name: 'p_WAIC', x: DEGREES, y: pick('pWaic'), colour: tk.tab1, opacity },
            { name: 'p_loo', x: DEGREES, y: pick('pLoo'), colour: tk.tab2, opacity },
            { name: 'γ (MacKay)', x: DEGREES, y: pick('gamma'), colour: tk.tab0, dash: 'dashed', opacity },
            { name: 'coefficients d + 1', x: DEGREES, y: DEGREES.map((k) => k + 1), colour: tk.fg, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          title: 'effective number of parameters',
          x: { label: 'polynomial degree', limits: [-0.3, 9.3] },
          y: { label: 'effective number of parameters', limits: pRange },
        },
      )
    },
    [pick, pRange, stale, tk],
  )
  const handle = (
    <DraggableLine
      axis="x"
      value={d}
      onChange={(x) => setDegree(Math.max(0, Math.min(9, Math.round(x))))}
      min={0}
      max={9}
      step={1}
      label="degree"
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="WAIC and PSIS-LOO against the truth"
      caption="Bayesian polynomial regression of degree 0 to 9 on n points of y = sin(πx) + σε, with a N(0, 1/α) prior on each coefficient and the noise known. From S posterior draws, the lppd scores the posterior predictive on the training points; WAIC and PSIS-LOO subtract their estimates of its optimism. The truth is the elpd of each posterior predictive on n new points, measured on 2,000 fresh points. Left: the three estimates and the truth. Right: the effective numbers of parameters p_WAIC and p_loo, beside MacKay's γ and the number of coefficients d + 1; once the degree fits the data and the prior is weak (small α) they track d + 1, and a strong prior pulls them below it. At degrees 0 and 1 the model misfits the sine badly, and they exceed d + 1: the penalty grows with the misfit, because a point the model cannot fit has a log-likelihood that varies a lot across the posterior. Drag the vertical line to read one degree."
      controls={
        <>
          <NumberField
            label="data points n"
            value={n}
            onChange={setN}
            min={8}
            max={200}
            integer
            ladder={[10, 30, 100]}
            slider={false}
          />
          <NumberField
            label="noise σ (known to the model)"
            value={noise}
            onChange={setNoise}
            min={0.05}
            max={1}
            step={0.05}
            slider={false}
          />
          <NumberField
            label="prior precision α of each weight"
            value={alpha}
            onChange={setAlpha}
            min={0.001}
            max={100}
            log
            ladder={[0.01, 0.1, 1, 10]}
            slider={false}
          />
          <NumberField
            label="posterior draws S"
            value={draws}
            onChange={setDraws}
            min={100}
            max={4000}
            integer
            ladder={[500, 1000, 4000]}
            slider={false}
          />
          <NumberField label="dataset" value={seed} onChange={setSeed} min={1} max={999} integer slider={false} />
          <NumberField
            label="degree shown"
            value={degree}
            onChange={setDegree}
            min={0}
            max={9}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        {
          label: `degree ${d}: lppd / WAIC / PSIS-LOO / truth`,
          value: `${fmt(r.lppd)} / ${fmt(r.waic)} / ${fmt(r.loo)} / ${fmt(r.truth)}`,
        },
        { label: 'standard error of the WAIC elpd', value: fmt(r.se) },
        { label: `degree ${d}: p_WAIC / p_loo / γ`, value: `${fmt(r.pWaic)} / ${fmt(r.pLoo)} / ${fmt(r.gamma)}` },
        { label: `degree ${d}: points with k̂ above the threshold`, value: `${r.bad}` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildElpd} overlay={handle} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildP} overlay={handle} />
      </div>
    </FigureFrame>
  )
}

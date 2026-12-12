import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useTokens } from 'omai-render/react'
import { dic, waic } from 'omai-engine/probprog'
import { drawData, fmt, logLikAtMean, logLikDraws, polynomialEvidence } from '../_shared/blr'

const LOG_ALPHAS = Array.from({ length: 25 }, (_, i) => -3 + i * 0.25)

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
 * The effective number of parameters of a Bayesian polynomial regression as the prior tightens: DIC's p_D and p_V and
 * WAIC's p_WAIC from posterior draws, beside the exact γ of the linear-Gaussian model and the coefficient count.
 */
export function EffectiveParameters() {
  const tk = useTokens()
  const [degree, setDegree] = useState(7)
  const [n, setN] = useState(30)
  const [noise, setNoise] = useState(0.3)
  const [draws, setDraws] = useState(1000)
  const [seed, setSeed] = useState(1)
  const [logAlpha, setLogAlpha] = useState(0)
  const latest = useMemo(() => ({ degree, n, noise, draws, seed }), [degree, n, noise, draws, seed])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const rows = useMemo(() => {
    const { degree, n, noise, draws, seed } = settled
    const data = drawData(`dic/${seed}`, n, noise)
    const beta = 1 / (noise * noise)
    return LOG_ALPHAS.map((la) => {
      const { X, ev } = polynomialEvidence(data.x, data.y, degree, 10 ** la, beta)
      const L = logLikDraws(ev, X, data.y, draws, `dic/draws/${seed}/${la}`)
      const d = dic(L, logLikAtMean(ev, X, data.y))
      return { pD: d.pD, pV: d.pV, dic: d.dic, pWaic: waic(L).p, gamma: ev.gamma }
    })
  }, [settled])
  const snap = (v: number) => Math.max(-3, Math.min(3, Math.round(v * 4) / 4))
  const j = Math.max(0, Math.min(LOG_ALPHAS.length - 1, Math.round((logAlpha + 3) * 4)))
  const r = rows[j]
  const top = Math.max(...rows.flatMap((row) => [row.pD, row.pV, row.pWaic, row.gamma]), settled.degree + 1)
  const yRange = useHeldRange([0, top * 1.05], `${settled.degree}`)
  const build = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      return cartesian(
        [
          lines([
            { name: 'p_D', x: LOG_ALPHAS, y: rows.map((row) => row.pD), colour: tk.tab0, opacity },
            { name: 'p_V', x: LOG_ALPHAS, y: rows.map((row) => row.pV), colour: tk.tab1, opacity },
            { name: 'p_WAIC', x: LOG_ALPHAS, y: rows.map((row) => row.pWaic), colour: tk.tab2, opacity },
            {
              name: 'γ (exact)',
              x: LOG_ALPHAS,
              y: rows.map((row) => row.gamma),
              colour: tk.fg,
              dash: 'dashed',
              opacity,
            },
            {
              name: 'coefficients d + 1',
              x: [-3, 3],
              y: [settled.degree + 1, settled.degree + 1],
              colour: tk.fg,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'log₁₀ prior precision α', limits: [-3, 3] },
          y: { label: 'effective number of parameters', limits: yRange },
        },
      )
    },
    [rows, settled, yRange, stale, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Effective parameters as the prior tightens"
      caption="A Bayesian polynomial regression of fixed degree on n points of y = sin(πx) + σε, with a N(0, 1/α) prior on each of its d + 1 coefficients. Against the prior precision α: DIC's p_D (posterior mean deviance minus the deviance at the posterior mean) and p_V (half the posterior variance of the deviance), WAIC's p_WAIC, all from S posterior draws, and the exact effective number γ of the linear-Gaussian model. A vague prior (left) leaves every coefficient to the data and the counts approach d + 1; a tight prior (right) fixes the coefficients and the counts fall towards zero. p_D tracks γ closely here, because the posterior is Gaussian and the posterior mean is a good summary; p_V does not, because the prior pulls the posterior mean away from the best fit. Drag the vertical line to read one value of α."
      controls={
        <>
          <NumberField
            label="polynomial degree"
            value={degree}
            onChange={setDegree}
            min={1}
            max={12}
            integer
            ladder={[3, 7, 10]}
            slider={false}
          />
          <NumberField
            label="data points n"
            value={n}
            onChange={setN}
            min={10}
            max={200}
            integer
            ladder={[15, 30, 100]}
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
            label="log₁₀ α shown"
            value={logAlpha}
            onChange={setLogAlpha}
            min={-3}
            max={3}
            step={0.25}
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'log₁₀ α', value: `${LOG_ALPHAS[j]}` },
        { label: 'p_D / p_V / p_WAIC / γ', value: `${fmt(r.pD)} / ${fmt(r.pV)} / ${fmt(r.pWaic)} / ${fmt(r.gamma)}` },
        { label: 'DIC', value: fmt(r.dic, 4) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={LOG_ALPHAS[j]}
            onChange={(v) => setLogAlpha(snap(v))}
            min={-3}
            max={3}
            step={0.25}
            label="α"
          />
        }
      />
    </FigureFrame>
  )
}

import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

const ITEMS = 10
const IDX = Array.from({ length: ITEMS }, (_, i) => i + 1)
/** True click probability given examination, one per item (item 1 is the most relevant). */
const REL = [0.62, 0.55, 0.5, 0.42, 0.4, 0.33, 0.3, 0.24, 0.2, 0.15]
const REPS = 20

type Estimates = { naive: number[]; ips: number[]; clipped: number[] }

/**
 * Simulate `sessions` impressions of all ten items. The logging ranker sorts items by relevance plus Gaussian noise
 * (so relevant items are usually on top: rank is confounded with relevance). A click happens with probability
 * π(k)·r under the position-based model π(k) = k^(−η). Estimate each item's r by its click rate (naive), by the mean of
 * click/π(k) (IPS) and with weights capped at τ (clipped IPS).
 */
function simulate(seed: number, sessions: number, eta: number, noise: number, tau: number): Estimates {
  const r = new Generator(keyFromPath(0, seed))
  const prop = IDX.map((k) => k ** -eta)
  const z = toFlat(r.normal([sessions, ITEMS]))
  const u = toFlat(r.uniform([sessions, ITEMS]))
  const clicks = new Array<number>(ITEMS).fill(0)
  const ips = new Array<number>(ITEMS).fill(0)
  const clipped = new Array<number>(ITEMS).fill(0)
  for (let s = 0; s < sessions; s++) {
    const order = REL.map((rel, i) => ({ i, score: rel + noise * z[s * ITEMS + i] })).sort((a, b) => b.score - a.score)
    order.forEach(({ i }, k) => {
      if (u[s * ITEMS + k] < prop[k] * REL[i]) {
        clicks[i]++
        ips[i] += 1 / prop[k]
        clipped[i] += Math.min(1 / prop[k], tau)
      }
    })
  }
  return {
    naive: clicks.map((c) => c / sessions),
    ips: ips.map((c) => c / sessions),
    clipped: clipped.map((c) => c / sessions),
  }
}

const rmse = (est: number[]) => Math.sqrt(est.reduce((s, e, i) => s + (e - REL[i]) ** 2, 0) / ITEMS)

/** Naive click rates against IPS-corrected estimates of relevance under position bias. */
export function IpsClicks() {
  const t = useTokens()
  const { values, set } = useParams({ eta: 1, sessions: 500, noise: 0.1, tau: 5, seed: 1 })
  const { eta, sessions, noise, tau, seed } = values

  const one = useMemo(() => simulate(seed, sessions, eta, noise, tau), [seed, sessions, eta, noise, tau])
  // Spread across independent replications: the price of unbiasedness.
  const spread = useMemo(() => {
    const reps = Array.from({ length: REPS }, (_, k) => simulate(1000 + k, sessions, eta, noise, tau))
    const sd = (key: keyof Estimates) => {
      let total = 0
      for (let i = 0; i < ITEMS; i++) {
        const xs = reps.map((e) => e[key][i])
        const m = xs.reduce((a, b) => a + b, 0) / REPS
        total += xs.reduce((a, b) => a + (b - m) ** 2, 0) / (REPS - 1)
      }
      return Math.sqrt(total / ITEMS)
    }
    return { naive: sd('naive'), ips: sd('ips'), clipped: sd('clipped') }
  }, [sessions, eta, noise, tau])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'true relevance $r$', x: IDX, y: REL, colour: t.fg }]),
          points([
            { name: 'naive click rate', x: IDX, y: one.naive, colour: t.tab0 },
            { name: 'IPS estimate', x: IDX, y: one.ips, colour: t.tab1 },
            { name: `clipped IPS ($\\tau$ = ${tau})`, x: IDX, y: one.clipped, colour: t.tab2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'item (1 = most relevant)', limits: [0.5, 10.5] },
          y: { label: 'click probability if examined', limits: [0, 1] },
        },
      ),
    [one, tau, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Correcting click rates for position"
      controls={
        <>
          <NumberField
            label="position bias $\eta$"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={0}
            max={2}
            step={0.1}
          />
          <NumberField
            label="sessions logged"
            value={sessions}
            onChange={(v) => set({ sessions: v })}
            min={50}
            max={3000}
            step={50}
            integer
          />
          <NumberField
            label="logging-rank noise"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            step={0.02}
          />
          <NumberField
            label="clipping cap $\tau$"
            value={tau}
            onChange={(v) => set({ tau: v })}
            min={1}
            max={20}
            step={0.5}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
        </>
      }
      readouts={[
        { label: 'RMSE naive', value: formatNumber(rmse(one.naive)) },
        { label: 'RMSE IPS', value: formatNumber(rmse(one.ips)) },
        { label: 'RMSE clipped', value: formatNumber(rmse(one.clipped)) },
        { label: 'spread naive', value: formatNumber(spread.naive) },
        { label: 'spread IPS', value: formatNumber(spread.ips) },
        { label: 'spread clipped', value: formatNumber(spread.clipped) },
      ]}
      caption="Ten items are shown in every session, ranked by a logging model that orders them by true relevance plus noise, so the most relevant items usually sit at the top. Clicks follow the position-based model with examination $\pi(k) = k^{-\eta}$. The naive click rate estimates $\pi(k) r$, not $r$, and collapses for items that are usually low in the list. Weighting each click by $1/\pi(k)$ removes the bias, at the cost of spread: the readout gives the standard deviation of each estimator over 20 independent logs. Capping weights at $\tau$ trades some of the bias back for lower spread."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}

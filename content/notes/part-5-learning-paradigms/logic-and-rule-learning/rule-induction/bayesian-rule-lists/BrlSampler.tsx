import { type ReactNode, useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  Readouts,
  type ReadoutItem,
  ResponsiveChart,
  Select,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import { bayesianRuleListTrace, ruleListLogPosterior, ruleProbabilities } from '../_shared/brl-sampler'
import { type Antecedent, mineAntecedents, nominalConditions, ruleText } from '../_shared/rule-conditions'
import { titanicRows, TITANIC_LEVELS, TITANIC_NAMES } from '../_shared/rule-figures'

const LENGTHS = [
  { value: 1, label: '1' },
  { value: 2, label: '2' },
] as const

const text = (a: Antecedent) => ruleText(a.conditions, { names: TITANIC_NAMES, levels: TITANIC_LEVELS })

/** Readouts in titled groups, drawn under the charts. */
function ReadoutGroups({ groups }: { groups: readonly { title: ReactNode; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex w-full flex-col gap-3">
      {groups.map((g, k) => (
        <div key={k} className="flex flex-col gap-1">
          <div className="text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

/** A y range that only grows (aifn's `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** The value once it has stopped changing for `ms` (a heavy run waits for a slider to stop). Memoise what you pass. */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    if (Object.is(value, settled)) return
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, settled, ms])
  return settled
}

/** Metropolis-Hastings over decision lists for Titanic survival: the chain, the current list and its rule probabilities. */
export function BrlSampler() {
  const tokens = useTokens()
  const { values, set } = useParams({ lambda: 3, eta: 1, maxLength: 2 as 1 | 2, steps: 2000, seed: 1 })
  const { lambda, eta, maxLength, steps, seed } = values

  const data = useMemo(() => titanicRows(), [])
  const ants = useMemo(
    () => mineAntecedents(data.rows, nominalConditions([4, 2, 2]), { minSupport: 0.01, maxLength }),
    [data, maxLength],
  )
  // The chain is rerun once the inputs stop changing; the last chain stays drawn, faded, until then.
  const inputs = useMemo(() => ({ ants, lambda, eta, steps, seed }), [ants, lambda, eta, steps, seed])
  const settled = useSettled(inputs)
  const stale = settled !== inputs
  const chain = useMemo(
    () =>
      bayesianRuleListTrace(settled.ants, data.y, 2, keyFromPath(0, 'brl', settled.seed), {
        lambda: settled.lambda,
        eta: settled.eta,
        alpha: 1,
        steps: settled.steps,
      }),
    [settled, data],
  )
  const lengths = useMemo(() => {
    const kept = chain.slice(Math.floor(chain.length / 2))
    const counts = new Map<number, number>()
    for (const c of kept) counts.set(c.list.length, (counts.get(c.list.length) ?? 0) + 1)
    const xs = [...counts.keys()].sort((a, b) => a - b)
    return { x: xs, y: xs.map((k) => (counts.get(k) ?? 0) / kept.length) }
  }, [chain])

  const playback = usePlayback(Math.max(1, chain.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [chain, pause, seek])
  const at = Math.min(playback.frame, chain.length - 1)
  const s = chain[at]
  const describe = (list: number[]) => {
    const score = ruleListLogPosterior(list, settled.ants, data.y, 2, {
      lambda: settled.lambda,
      eta: settled.eta,
      alpha: 1,
    })
    const probs = ruleProbabilities(score.counts)
    return {
      score,
      lines: [
        ...list.map(
          (j, k) => `${k === 0 ? 'if' : 'else if'} ${text(settled.ants[j])} then ${formatNumber(probs[k][1])}`,
        ),
        `else ${formatNumber(probs[list.length][1])}`,
      ],
      counts: score.counts,
    }
  }
  const current = useMemo(() => describe(s?.list ?? []), [s, settled, data]) // eslint-disable-line react-hooks/exhaustive-deps
  const best = useMemo(() => describe(s?.best ?? []), [s, settled, data]) // eslint-disable-line react-hooks/exhaustive-deps

  // Thin the trace for drawing: at most 600 points.
  const upTo = useMemo(() => {
    const stride = Math.max(1, Math.ceil(chain.length / 600))
    return chain.filter((c, t) => (t % stride === 0 || t === chain.length - 1) && c.t <= at)
  }, [chain, at])
  const yRange = useHeldRange(
    niceRange(
      padRange(extentOf([...upTo.map((c) => c.logPosterior), ...upTo.map((c) => c.bestLogPosterior)]) ?? [0, 1], 0.04),
    ),
  )

  const buildTrace = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'current list',
              x: upTo.map((c) => c.t),
              y: upTo.map((c) => c.logPosterior),
              colour: tokens.tab0,
              opacity: stale ? 0.4 : 1,
            },
            {
              name: 'best so far',
              x: upTo.map((c) => c.t),
              y: upTo.map((c) => c.bestLogPosterior),
              colour: tokens.fg,
              dash: 'dashed',
              opacity: stale ? 0.4 : 1,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'MCMC step', limits: [0, Math.max(1, chain.length - 1)] },
          y: { label: 'log posterior (nats)', limits: yRange },
        },
      ),
    [upTo, chain.length, yRange, stale, tokens],
  )
  const buildLengths = useCallback(
    (fig: Figure) => {
      const lo = Math.min(0, ...lengths.x)
      const hi = Math.max(1, ...lengths.x)
      return cartesian(
        lengths.x.length > 0
          ? [
              histogram(lengths.x, {
                bins: lengths.x.flatMap((k) => [k - 0.4, k + 0.4]),
                weights: lengths.y,
                name: 'list length',
                colour: tokens.tab1,
                opacity: stale ? 0.4 : 1,
              }),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'list length m', limits: [lo - 0.5, hi + 0.5], ticks: { interval: 1 } },
          y: { label: 'share of the second half', limits: [0, 1] },
        },
      )
    },
    [lengths, stale, tokens],
  )

  if (!s) return null
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sampling decision lists for Titanic survival"
      caption={`Metropolis-Hastings over decision lists built from the ${ants.length} antecedents of at most ${maxLength} conditions with support of at least 1% (class, sex and age of the 2201 people aboard). Each step proposes to move, add or remove one antecedent and accepts with the Metropolis-Hastings probability; the chain starts from the empty list. Left: the log posterior of the current list (accepted moves only change it) and of the best list so far. Right: the length of the sampled lists over the second half of the chain. The readouts give the current and the best list with each rule's posterior mean survival probability. λ moves the sampled lengths: with λ = 1 the best list found is two rules (adult men, then 3rd class), with λ = 8 and η = 2 the chain wanders among lists of about ten rules, a third of which capture nobody because earlier rules took their rows. With antecedents of one condition the lists must chain several rules to reach the interaction of sex and age that one two-condition antecedent states directly, and the best posterior is lower. Step through with the player.`}
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="prior mean length λ"
              value={lambda}
              onChange={(v) => set({ lambda: v })}
              min={0.5}
              max={12}
              step={0.5}
              ladder={[1, 3, 8]}
            />
            <NumberField
              label="prior mean conditions η"
              value={eta}
              onChange={(v) => set({ eta: v })}
              min={0.5}
              max={3}
              step={0.5}
              ladder={[1, 2]}
            />
            <Select
              label="conditions per antecedent, at most"
              value={maxLength}
              options={LENGTHS}
              onChange={(v) => set({ maxLength: v })}
            />
            <NumberField
              label="MCMC steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={100}
              max={20000}
              integer
              ladder={[500, 2000, 10000]}
            />
            <NumberField label="chain seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          </div>
          <Player controller={playback} stamp={(k) => `step ${k} of ${chain.length - 1}`} />
        </div>
      }
    >
      <div className="flex w-full flex-col gap-3">
        <div className="grid gap-4 md:grid-cols-[62fr_38fr]">
          <ResponsiveChart className="min-w-0" aspect={446 / 280} build={buildTrace} />
          <ResponsiveChart
            className="min-w-0"
            aspect={274 / 280}
            narrowAspect={1.4}
            narrowBelow={200}
            build={buildLengths}
          />
        </div>
        <ReadoutGroups
          groups={[
            {
              title: `step ${s.t}: proposal ${s.proposal}, ${s.accepted ? 'accepted' : 'rejected'}`,
              items: [
                {
                  label: 'log prior + log likelihood',
                  value: `${formatNumber(current.score.logPrior)} + ${formatNumber(current.score.logLikelihood)} = ${formatNumber(current.score.logPosterior)}`,
                },
                ...current.lines.map((l, k) => ({
                  label: `${k + 1}`,
                  value: `${l}  (${current.counts[k][0]} died : ${current.counts[k][1]} survived)`,
                })),
              ],
            },
            {
              title: `best list so far, log posterior ${formatNumber(s.bestLogPosterior)}`,
              items: best.lines.map((l, k) => ({ label: `${k + 1}`, value: l })),
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}

import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { exactMoveValues, noisyNetwork, POSITIONS, searchTrace } from '../_shared/tictactoe'

const SIMS = 300
const NAMES = ['top left', 'top', 'top right', 'left', 'centre', 'right', 'bottom left', 'bottom', 'bottom right']

/** Share of root visits on the moves with the best exact value, after each simulation, averaged over seeds. */
function bestShare(visits: readonly (readonly number[])[], best: readonly number[]): number[] {
  return visits.map((v, t) => (t === 0 ? Number.NaN : best.reduce((acc, i) => acc + (v[i] ?? 0), 0) / t))
}

/**
 * UCT with random rollouts against PUCT guided by a stand-in policy-value network (a prior that favours one chosen move
 * and an exact value corrupted by noise): the share of the search's visits on the best moves against simulations.
 */
export function PriorAndValue() {
  const t = useTokens()
  const { values, set } = useParams({
    position: 'block' as string,
    guess: 2,
    strength: 0.6,
    noise: 0.3,
    c: 1.5,
    runs: 10,
  })
  const { strength, noise, c, runs } = values
  const position = POSITIONS.find((p) => p.id === values.position) ?? POSITIONS[0]!
  const exact = useMemo(() => exactMoveValues(position), [position])
  const guess = exact.actions.includes(values.guess) ? values.guess : (exact.actions[0] ?? 0)
  const bestIdx = useMemo(() => {
    const top = Math.max(...exact.values)
    return exact.values.flatMap((v, i) => (v === top ? [i] : []))
  }, [exact])

  const curves = useMemo(() => {
    const uct = new Array<number>(SIMS + 1).fill(0)
    const puct = new Array<number>(SIMS + 1).fill(0)
    for (let r = 0; r < runs; r++) {
      const a = bestShare(searchTrace(position, SIMS, 100 + r, {}).visits, bestIdx)
      const net = noisyNetwork(position, guess, strength, noise, 100 + r)
      const b = bestShare(
        searchTrace(position, SIMS, 100 + r, { prior: net.prior, value: net.value, c }).visits,
        bestIdx,
      )
      for (let i = 0; i <= SIMS; i++) {
        uct[i]! += (a[i] ?? 0) / runs
        puct[i]! += (b[i] ?? 0) / runs
      }
    }
    return { uct, puct }
  }, [position, bestIdx, guess, strength, noise, c, runs])

  const build = useCallback(
    (fig: Figure) => {
      const xs = Array.from({ length: SIMS }, (_, i) => i + 1)
      return cartesian(
        [
          lines([
            { name: 'UCT, random rollouts', x: xs, y: curves.uct.slice(1), colour: t.tab0, width: 2 },
            { name: 'PUCT, prior and value', x: xs, y: curves.puct.slice(1), colour: t.tab1, width: 2 },
          ]),
        ],
        {
          figure: fig,
          title: `share of root visits on the best move, mean of ${runs} searches`,
          x: { label: 'simulations', scale: 'log', limits: [1, SIMS] },
          y: { label: 'share of visits', limits: [0, 1] },
        },
      )
    },
    [curves, runs, t],
  )

  const prior = exact.actions.map((a) => (1 - strength) / exact.actions.length + (a === guess ? strength : 0))
  const at = (xs: readonly number[], n: number) => formatNumber(xs[n] ?? Number.NaN)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What a policy prior and a value estimate buy a search"
      caption={`The tic-tac-toe positions of the Monte Carlo tree search note. UCT selects by $Q + \\sqrt{2} \\sqrt{\\ln N / n}$ and scores each new leaf by one random game to the end. PUCT selects by $Q + c P \\sqrt{N} / (1 + n)$, the AlphaZero rule, with a stand-in for a trained network: the prior $P$ puts weight $\\lambda$ on one chosen move at the root and spreads the rest evenly, and the leaf value is the exact game value plus Gaussian noise of standard deviation $\\sigma$, cut to [−1, 1]. The curves show the share of the root's visits that went to the move or moves with the best exact value, averaged over searches with different seeds. A prior on the right move gives PUCT a head start. A prior on a losing move costs some early visits, until the value estimates of that move's replies show the loss. Large noise in the value slows both recoveries.`}
      controls={
        <>
          <Select
            label="position"
            value={values.position}
            options={POSITIONS.map((p) => ({ value: p.id, label: p.label }))}
            onChange={(v) => set({ position: v })}
          />
          <Select
            label="move the prior favours"
            value={guess}
            options={exact.actions.map((a, i) => ({
              value: a,
              label: `${NAMES[a]} (exact value ${exact.values[i]})`,
            }))}
            onChange={(v) => set({ guess: v })}
          />
          <NumberField
            label="prior weight $\lambda$"
            value={strength}
            onChange={(v) => set({ strength: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="value noise $\sigma$"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={2}
            step={0.05}
            ladder={[0, 0.3, 1]}
          />
          <NumberField
            label="PUCT constant $c$"
            value={c}
            onChange={(v) => set({ c: v })}
            min={0.1}
            max={5}
            step={0.1}
            ladder={[0.5, 1.5, 3]}
          />
          <NumberField
            label="searches averaged"
            value={runs}
            onChange={(v) => set({ runs: v })}
            min={1}
            max={50}
            step={1}
            integer
            ladder={[1, 10, 30]}
          />
        </>
      }
      readouts={[
        {
          label: 'best move(s)',
          value: bestIdx.map((i) => NAMES[exact.actions[i] ?? 0]).join(', '),
        },
        {
          label: 'prior $P$ at the root',
          value: exact.actions.map((a, i) => `${NAMES[a]} ${formatNumber(prior[i] ?? 0)}`).join(', '),
        },
        {
          label: 'share on best after 10 simulations (UCT / PUCT)',
          value: `${at(curves.uct, 10)} / ${at(curves.puct, 10)}`,
        },
        {
          label: `share on best after ${SIMS} simulations (UCT / PUCT)`,
          value: `${at(curves.uct, SIMS)} / ${at(curves.puct, SIMS)}`,
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}

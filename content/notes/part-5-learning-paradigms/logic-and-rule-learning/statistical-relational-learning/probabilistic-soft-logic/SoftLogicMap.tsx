import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'
import { sweepPrior, TIES, VOTERS, votingMap } from '../_shared/soft-logic'

const GRID = Array.from({ length: 41 }, (_, i) => i * 0.05)
/** Three decimals: the interior-point solver leaves truth values at a bound within about 1e-4 of it. */
const fmt = (v: number) => formatNumber(Math.round(v * 1000) / 1000, { digits: 3 })
/** A potential counts as satisfied when its distance to satisfaction is below the solver's accuracy. */
const SATISFIED = 1e-4

/**
 * MAP truth values of a five-person voting chain in probabilistic soft logic: two observed voters at the ends, a
 * weighted rule that friends vote alike and a weighted prior against voting, solved as a linear or quadratic program.
 */
export function SoftLogicMap() {
  const t = useTokens()
  const { values, set } = useParams({ first: 0.9, last: 0.2, wFriends: 1, wPrior: 0.4, squared: false as boolean })
  const { first, last, wFriends, wPrior, squared } = values
  const input = useMemo(() => ({ first, last, wFriends, wPrior, squared }), [first, last, wFriends, wPrior, squared])
  const map = useMemo(() => votingMap(input), [input])
  const sweep = useMemo(() => sweepPrior(input, GRID), [input])
  const satisfied = map.distances.filter((d) => d < SATISFIED).length

  const spec: DiagramSpec = useMemo(
    () => ({
      unit: 40,
      nodes: VOTERS.map((name, k) => {
        const observed = k === 0 || k === VOTERS.length - 1
        return {
          id: name,
          x: k * 3.2,
          y: 0,
          shape: 'box' as const,
          w: 2.6,
          h: 1.1,
          small: true,
          tone: 0,
          label: `votes(${name})\n${fmt(map.truth[k] ?? 0)}${observed ? ' observed' : ''}`,
          ...(observed ? { filled: true } : { shade: map.truth[k] ?? 0 }),
        }
      }),
      edges: TIES.map((tie, k) => ({
        from: VOTERS[k] ?? '',
        to: VOTERS[k + 1] ?? '',
        route: 'straight' as const,
        arrow: 'none' as const,
        label: `friends ${tie}`,
      })),
    }),
    [map],
  )

  const build = useCallback(
    (fig: Figure) => {
      const slots = [t.tab0, t.tab1, t.tab2]
      return cartesian(
        [
          lines(
            [1, 2, 3].map((k, i) => ({
              name: `votes(${VOTERS[k]})`,
              x: GRID,
              y: sweep[i] ?? [],
              colour: slots[i],
              width: 2,
            })),
          ),
          points([
            {
              name: 'MAP at this prior weight',
              x: [wPrior, wPrior, wPrior],
              y: map.truth.slice(1, 4),
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'weight of the prior ¬votes(B)', limits: [0, 2] },
          y: { label: 'MAP truth value', limits: [0, 1] },
        },
      )
    },
    [sweep, map, wPrior, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="MAP inference in probabilistic soft logic"
      caption={`Five people in a chain of friendships with strengths 1, 0.8, 0.6 and 1. Anna's and emma's votes are observed truth values; bob's, chris's and dan's are unknown. The rule friends(A, B) ∧ votes(A) → votes(B), grounded in both directions along each friendship, has a hinge potential max(0, friends + votes(A) − 1 − votes(B)) and weight $w$; the prior ¬votes(B) has potential votes(B) for each unknown person. MAP inference minimises the weighted sum over truth values in $[0, 1]$: a linear program for linear hinges, a convex quadratic program for squared hinges. The chart sweeps the prior's weight (drag the line to set it); the boxes show the MAP truth values at that weight. Linear hinges give piecewise-constant answers that sit at vertices, often at exactly 0 or at a value an observation fixes. At a weight where two vertices tie, every point between them is a MAP state, and the interior-point solver returns one inside that face. Squared hinges move smoothly and spread the disagreement over several rules.`}
      controls={
        <>
          <NumberField
            label="votes(anna), observed"
            value={first}
            onChange={(v) => set({ first: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="votes(emma), observed"
            value={last}
            onChange={(v) => set({ last: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="weight: friends vote alike"
            value={wFriends}
            onChange={(v) => set({ wFriends: v })}
            min={0}
            max={5}
            step={0.1}
          />
          <Toggle label="squared hinges" value={squared} onChange={(v) => set({ squared: v })} />
        </>
      }
      readouts={[
        { label: 'prior weight', value: fmt(wPrior) },
        { label: 'MAP (bob, chris, dan)', value: map.truth.slice(1, 4).map(fmt).join(', ') },
        { label: 'objective at the MAP state', value: fmt(map.objective) },
        { label: 'ground potentials satisfied', value: `${satisfied} of ${map.potentials.length}` },
      ]}
    >
      <Diagram spec={spec} ariaLabel="Five voters in a chain, each box shaded by its MAP truth value" />
      <ResponsiveChart
        aspect={720 / 260}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={wPrior}
            onChange={(x) => set({ wPrior: Math.round(x * 100) / 100 })}
            min={0}
            max={2}
            step={0.01}
            label="prior weight"
          />
        }
      />
    </FigureFrame>
  )
}

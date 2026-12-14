import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import {
  aprioriFrames,
  latticeEdges,
  latticeNodes,
  type NodeStatus,
  WORKED_BASKETS,
  WORKED_INITIALS,
} from '../_shared/lattice'

const M = WORKED_INITIALS.length
const N = WORKED_BASKETS.length

/** Apriori on the ten baskets of the worked example, one level at a time: join, prune, count. */
export function AprioriLattice() {
  const t = useTokens()
  const { values: state, set } = useParams({ minCount: 3 })
  const minCount = state.minCount

  const nodes = useMemo(() => latticeNodes(M, WORKED_INITIALS), [])
  const edges = useMemo(() => latticeEdges(nodes), [nodes])
  const frames = useMemo(() => aprioriFrames(WORKED_BASKETS, M, minCount / N, nodes), [minCount, nodes])

  const playback = usePlayback(frames.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [frames, pause, seek])
  const frame = frames[Math.min(playback.frame, frames.length - 1)]

  const build = useCallback(
    (fig: Figure) => {
      const groups: { status: NodeStatus; name: string; colour: string; symbol?: string; size?: number }[] = [
        { status: 'unseen', name: 'not generated', colour: t.muted, size: 6 },
        { status: 'frequent', name: 'counted, frequent', colour: t.tab0, size: 11 },
        { status: 'infrequent', name: 'counted, infrequent', colour: t.tab1, size: 11 },
        { status: 'pruned', name: 'pruned without counting', colour: t.tab2, size: 11 },
        { status: 'candidate', name: 'candidate', colour: t.fg, symbol: 'diamond', size: 12 },
      ]
      const sets: PointSet[] = []
      for (const g of groups) {
        const idx = nodes.flatMap((_, i) => (frame.status[i] === g.status ? [i] : []))
        if (idx.length === 0) continue
        sets.push({
          name: g.name,
          x: idx.map((i) => nodes[i].x),
          y: idx.map((i) => nodes[i].y),
          colour: g.colour,
          symbol: g.symbol,
          size: g.size,
        })
      }
      return cartesian(
        [
          lines([{ name: 'subset of', x: edges.x, y: edges.y, colour: t.muted, width: 0.8, opacity: 0.5 }]),
          points(sets),
          points([
            {
              x: nodes.map((n) => n.x),
              y: nodes.map((n) => n.y),
              symbol: 'none',
              labels: nodes.map((n) => n.label),
              labelPosition: 'top',
              labelColour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          x: { limits: [-5.2, 5.2], show: false, splitLine: false },
          y: { limits: [0.5, M + 0.6], show: false, splitLine: false },
        },
      )
    },
    [nodes, edges, frame, t],
  )

  const what =
    frame.phase === 'start'
      ? 'nothing counted yet'
      : frame.phase === 'join'
        ? `join: ${frame.joined} candidates of size ${frame.k}`
        : frame.phase === 'prune'
          ? `prune: ${frame.pruned} candidates with an infrequent subset removed`
          : frame.phase === 'count'
            ? `count: ${frame.frequent} of ${frame.counted} candidates frequent`
            : `no candidates of size ${frame.k}: stop`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Apriori on the itemset lattice"
      playback={playback}
      caption={`The 31 non-empty itemsets of the five items B (bread), M (milk), E (eggs), J (jam) and C (cola), one row per size, with lines from each itemset to its supersets one item larger. Grey itemsets are not generated yet; counted ones are blue when frequent and orange when infrequent, pruned ones green, and the current candidates ink diamonds. Step through Apriori with the player (omai-engine's aprioriAlgorithm) on the ten baskets of the worked example: each level joins frequent itemsets that share all but their last item, prunes candidates with an infrequent subset without counting them, and counts the rest. At a minimum count of 3, cola is infrequent at level 1, so no larger itemset containing it is ever generated, and at level 3 BMJ and BEJ are pruned because MJ and EJ are infrequent. Brute force would count all 31 itemsets.`}
      controls={
        <>
          <NumberField
            label="minimum support count (of 10 baskets)"
            value={minCount}
            onChange={(v) => set({ minCount: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
          <Player controller={playback} />
        </>
      }
      readouts={[
        { label: 'level', value: frame.k === 0 ? '–' : String(frame.k) },
        { label: 'step', value: what },
        { label: 'itemsets counted so far', value: `${frame.countedTotal} of 31` },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} build={build} />
    </FigureFrame>
  )
}

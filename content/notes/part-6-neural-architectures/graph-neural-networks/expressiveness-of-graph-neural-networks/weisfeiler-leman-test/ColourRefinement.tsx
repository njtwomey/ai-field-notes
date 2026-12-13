import { useCallback, useEffect, useMemo } from 'react'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, Player, ResponsiveChart, useParams, usePlayback, useTokens, Select } from 'omai-render/react'
import { drawingRange, graphChart, graphLayers } from '../_shared/graph-layers'
import { pairById, PAIRS } from '../_shared/graph-pairs'
import { refine } from '../_shared/wl-graphs'

const PAIR_OPTIONS = PAIRS.map((p) => ({ value: p.id, label: p.label }))

const labels = (cs: readonly number[]) => cs.map((c) => String(c + 1))

const histogramText = (h: readonly number[]) =>
  h
    .map((count, c) => (count > 0 ? `${count} × colour ${c + 1}` : null))
    .filter(Boolean)
    .join(', ')

/** Colour refinement on two graphs at once, with one shared palette, one round per step. */
export function ColourRefinement() {
  const { values, set } = useParams({ pair: 'path-star' })
  const pair = pairById(values.pair)
  const t = useTokens()
  const trace = useMemo(() => refine([pair.left.graph, pair.right.graph]), [pair])
  const count = trace.stable + 1
  const pb = usePlayback(count, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const round = Math.min(pb.frame, count - 1)
  const colours = trace.colours[round]
  const classes = trace.classes[round]
  const [hl, hr] = trace.histograms[round]
  const tied = hl.length === hr.length && hl.every((v, i) => v === hr[i])
  const range = useMemo(() => drawingRange([pair.left, pair.right]), [pair])
  const panel = useCallback(
    (k: 0 | 1) => (fig: Figure) => {
      const d = k === 0 ? pair.left : pair.right
      const names = Array.from({ length: classes }, (_, c) => `colour ${c + 1}`)
      const layers = graphLayers(d, t, { classes: colours[k], classNames: names, labels: labels(colours[k]) })
      return graphChart(fig, layers, range, d.name)
    },
    [pair, colours, classes, t, range],
  )
  const buildLeft = useMemo(() => panel(0), [panel])
  const buildRight = useMemo(() => panel(1), [panel])
  const verdict =
    trace.distinguishedAt >= 0
      ? `histograms differ from round ${trace.distinguishedAt}: not isomorphic`
      : 'histograms equal at the stable round: the test is inconclusive'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Colour refinement on two graphs"
      playback={pb}
      controls={
        <>
          <Select
            label="pair of graphs"
            value={values.pair}
            options={PAIR_OPTIONS}
            onChange={(v) => set({ pair: v })}
          />
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `round ${f === trace.stable && f > 0 ? `${f} (stable)` : f}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'round', value: String(round) },
        { label: 'colours in use', value: String(classes) },
        { label: pair.left.name, value: histogramText(hl) },
        { label: pair.right.name, value: histogramText(hr) },
        { label: 'this round', value: tied ? 'histograms equal' : 'histograms differ' },
        { label: 'verdict', value: verdict },
      ]}
      caption={`${pair.note} Every node starts with colour 1. Each round gives a node a new colour for each distinct pair of its old colour and the multiset of its neighbours' old colours; the numbering is shared by both graphs, so equal numbers mean equal signatures. Step through the rounds with the player; the last round is the first one that splits no colour class.`}
    >
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildLeft} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildRight} />
      </div>
    </FigureFrame>
  )
}

import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { MathText } from '@/components/content/MathText'
import { link, variable } from '@/components/diagram/components'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramEdge, DiagramNode } from '@/components/diagram/types'
import { BOARDS, PINS, QUERY, pinBoardWalks, visitCounts } from '../_shared/pin-board-walks'

const MAX_WALKS = 60

const PIN_IDS = Array.from({ length: PINS }, (_, i) => i + 1)
const pinId = (p: number) => `p${p}`
const boardId = (b: number) => `b${b + 1}`

const PIN_GAP = 1.3
const NODES: DiagramNode[] = [
  ...PIN_IDS.map((p) => variable(pinId(p), PIN_GAP * (p - 1), 2.6, `$p_${p}$`, { w: 0.85, h: 0.85 })),
  ...BOARDS.map((_, b) => variable(boardId(b), PIN_GAP * (0.5 + 1.75 * b), 0, `$b_${b + 1}$`, { w: 0.85, h: 0.85 })),
]
const BASE_EDGES: DiagramEdge[] = BOARDS.flatMap((pins, b) => pins.map((p) => link(boardId(b), pinId(p), false)))

/** An axis top that only grows. */
function useHeldTop(top: number): number {
  const [held, setHeld] = useState(top)
  if (top > held) setHeld(top)
  return Math.max(top, held)
}

/** Random-walk neighbourhood sampling and importance pooling, as in PinSage, on a nine-pin, five-board graph. */
export function NeighbourhoodSampling() {
  const t = useTokens()
  const { values, set } = useParams({ walks: 12, length: 2, top: 3 })
  const n = values.walks
  const T = values.top

  const all = useMemo(() => pinBoardWalks(values.length, MAX_WALKS), [values.length])
  const counts = useMemo(() => visitCounts(all, n), [all, n])

  // Neighbourhood: the T non-query pins with the highest visit counts (ties broken by pin number), visited at least once.
  const neighbours = useMemo(
    () =>
      PIN_IDS.filter((p) => p !== QUERY && counts[p] > 0)
        .sort((a, b) => counts[b] - counts[a] || a - b)
        .slice(0, T),
    [counts, T],
  )
  const pooledTotal = neighbours.reduce((s, p) => s + counts[p], 0)

  const last = n > 0 ? all[n - 1] : undefined
  const spec = useMemo(() => {
    const hood = new Set(neighbours)
    const walkEdges: DiagramEdge[] = last
      ? last.boards.flatMap((b, s) => [
          link(pinId(last.pins[s]), boardId(b), true, { highlight: true }),
          link(boardId(b), pinId(last.pins[s + 1]), true, { highlight: true }),
        ])
      : []
    const nodes = NODES.map((node) => {
      const pin = node.id.startsWith('p') ? Number(node.id.slice(1)) : 0
      return { ...node, filled: hood.has(pin), highlight: pin === QUERY }
    })
    return { nodes, edges: [...BASE_EDGES, ...walkEdges] }
  }, [last, neighbours])

  // Visit counts as bars at each pin: the neighbourhood's in colour, the rest (and the query) in grey.
  const visitTop = useHeldTop(Math.max(1, ...counts))
  const buildBars = useCallback(
    (fig: Figure) => {
      const hood = new Set(neighbours)
      const bins = PIN_IDS.flatMap((p) => [p - 0.4, p + 0.4])
      const bars = (keep: (p: number) => boolean) => PIN_IDS.map((p) => (keep(p) ? counts[p] : 0))
      return cartesian(
        [
          histogram(PIN_IDS, { bins, weights: bars((p) => hood.has(p)), colour: t.tab0, opacity: 1 }),
          histogram(PIN_IDS, { bins, weights: bars((p) => !hood.has(p)), colour: t.muted, opacity: 1 }),
        ],
        {
          figure: fig,
          x: { label: 'pin', limits: [0, PINS + 1] },
          y: { label: 'visits', limits: [0, visitTop] },
        },
      )
    },
    [counts, neighbours, visitTop, t],
  )

  const path = last
    ? last.pins
        .map((p, s) => (s < last.boards.length ? `$p_${p} \\to b_${last.boards[s] + 1} \\to$ ` : `$p_${p}$`))
        .join('')
    : 'none yet'
  const weights = neighbours.length
    ? neighbours.map((p) => `$p_${p}$: ${(counts[p] / pooledTotal).toFixed(2)}`).join(', ')
    : 'empty'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Random-walk neighbourhoods and importance pooling"
      controls={
        <>
          <NumberField
            label="walks simulated"
            value={n}
            onChange={(v) => set({ walks: v })}
            min={0}
            max={MAX_WALKS}
            step={1}
            integer
          />
          <NumberField
            label="steps per walk"
            value={values.length}
            onChange={(v) => set({ length: v })}
            min={1}
            max={4}
            step={1}
            integer
          />
          <NumberField
            label="neighbourhood size T"
            value={T}
            onChange={(v) => set({ top: v })}
            min={1}
            max={6}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'latest walk', value: <MathText text={path} /> },
        { label: 'pooling weights', value: <MathText text={weights} /> },
      ]}
      caption={
        <MathText text="Pins sit on the bottom row and boards on the top; an edge means the pin is saved to the board. Every walk starts at the query pin $p_1$ (coloured) and repeats a step pin → random board → random pin of that board. Each pin reached is counted. Step through the walks with the arrows: the latest walk is drawn with arrows, the counts are the bars, and the $T$ most-visited pins other than $p_1$ (shaded) form the neighbourhood. Their pooling weights are the counts divided by the neighbourhood's total. Longer walks reach pins that share no board with $p_1$, such as $p_7$ and $p_8$." />
      }
    >
      <Diagram
        spec={spec}
        ariaLabel="Bipartite graph of nine pins and five boards with the latest random walk from pin 1 highlighted"
      />
      <ResponsiveChart aspect={720 / 220} narrowAspect={1.6} build={buildBars} />
    </FigureFrame>
  )
}

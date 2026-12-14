import { useCallback, useMemo, useState } from 'react'
import { cartesian, columns, points, vectorField } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { LOSSES, ndcg, rankingLoss, ranks, type LossId } from './ranking-losses'

type Preset = 'graded' | 'one' | 'two'

const PRESETS: Record<Preset, { label: string; rel: number[]; scores: number[] }> = {
  graded: { label: 'graded labels 0–3', rel: [2, 0, 3, 1, 0, 1], scores: [0.4, 1.3, -0.3, 0.8, -1.0, 0.1] },
  one: { label: 'one click', rel: [0, 0, 1, 0, 0, 0], scores: [0.4, 1.3, -0.3, 0.8, -1.0, 0.1] },
  two: { label: 'two clicks', rel: [1, 0, 1, 0, 0, 0], scores: [0.4, 1.3, -0.3, 0.8, -1.0, 0.1] },
}

const ITEMS = [0, 1, 2, 3, 4, 5]
const RANKS = ITEMS.map((r) => r + 1)
const LIMIT = 3
/** Item i is drawn at x = i + 1, so the axis and the readouts both number the items from 1. */
const X_RANGE: [number, number] = [0.5, 6.5]
const Y_RANGE: [number, number] = [-LIMIT, LIMIT]
const RANK_RANGE: [number, number] = [0.5, 6.5]
const clamp = (v: number) => Math.max(-LIMIT, Math.min(LIMIT, v))
const GROUP_NAMES = ['relevance 0', 'relevance 1', 'relevance 2', 'relevance 3']
const PRESET_OPTIONS: { value: Preset; label: string }[] = (Object.keys(PRESETS) as Preset[]).map((p) => ({
  value: p,
  label: PRESETS[p].label,
}))
/** Each item's handle moves only up and down its own column, inside the score range. */
const ON_COLUMN = ITEMS.map((i) => chain(alongAxis('y', i + 1), inBox([i + 1, i + 1], Y_RANGE)))
/** Whole-number tick labels only: items and ranks are counted. */
const whole = (v: number) => (Number.isInteger(v) ? String(v) : '')

/**
 * One list of six items with draggable scores. For the chosen loss, arrows show −∂L/∂s on every item (the direction a
 * gradient step moves it), scaled so the longest is one unit; the lower panel shows the same push by rank position.
 * Used across the loss-family notes, each opening on its own loss.
 */
export function RankingLossLab({
  initial = 'ranknet',
  losses = Object.keys(LOSSES) as LossId[],
  preset: initialPreset = 'graded',
}: {
  initial?: LossId
  losses?: LossId[]
  preset?: Preset
}) {
  const t = useTokens()
  const { values, set } = useParams({ loss: initial, preset: initialPreset })
  const { loss, preset } = values
  const lossOptions = useMemo(() => losses.map((id) => ({ value: id, label: LOSSES[id].label })), [losses])
  // Scores dragged by hand, stored with the labels they belong to: new labels start from that preset's scores.
  const [edited, setEdited] = useState<{ preset: Preset; scores: number[] } | null>(null)
  const scores = edited?.preset === preset ? edited.scores : PRESETS[preset].scores
  const rel = PRESETS[preset].rel

  const value = useMemo(() => rankingLoss(loss, scores, rel), [loss, scores, rel])
  const pos = useMemo(() => ranks(scores), [scores])

  const push = useMemo(() => {
    const out = Array<number>(ITEMS.length)
    ITEMS.forEach((i) => (out[pos[i]] = -value.grad[i]))
    return out
  }, [value, pos])

  const handlePoints = useMemo(() => ITEMS.map((i): [number, number] => [i + 1, scores[i]]), [scores])

  const order = [...ITEMS].sort((a, b) => pos[a] - pos[b]).map((i) => `${i + 1}`)
  const total = value.grad.reduce((a, g) => a + Math.abs(g), 0)
  const topShare =
    total > 0 ? ITEMS.filter((i) => pos[i] < 2).reduce((a, i) => a + Math.abs(value.grad[i]), 0) / total : 0

  const slots = useMemo(() => [t.tab0, t.tab1, t.tab2, t.tab3], [t])
  const pushRange = useHeldRange(niceRange(padRange(extentOf([...push, 0]) ?? [-1, 1], 0.05)))

  const buildScores = useCallback(
    (fig: Figure) => {
      const biggest = Math.max(...value.grad.map(Math.abs))
      const arrows =
        biggest < 1e-9
          ? []
          : ITEMS.filter((i) => Math.abs(value.grad[i]) > 1e-3 * biggest).map((i) => ({
              from: [i + 1, scores[i]] as const,
              to: [i + 1, scores[i] - value.grad[i] / biggest] as const,
              magnitude: 1,
            }))
      const levels = Math.max(...rel) + 1
      return cartesian(
        [
          points(
            GROUP_NAMES.slice(0, levels).flatMap((name, g) => {
              const members = ITEMS.filter((i) => rel[i] === g)
              return members.length
                ? [{ name, x: members.map((i) => i + 1), y: members.map((i) => scores[i]), colour: slots[g], size: 10 }]
                : []
            }),
          ),
          ...(arrows.length ? [vectorField(arrows, { colour: t.fg, head: 10, width: 2 })] : []),
        ],
        {
          figure: fig,
          x: { label: 'item', limits: X_RANGE, format: whole },
          y: { label: 'score s', limits: Y_RANGE },
        },
      )
    },
    [scores, rel, value, slots, t],
  )

  const buildPush = useCallback(
    (fig: Figure) =>
      cartesian(
        // Columns, not a weighted histogram: a negative push hangs below zero.
        [
          columns([
            {
              x: RANKS,
              height: push,
              width: 0.8,
              name: '$-\\partial L / \\partial s$ at each rank',
              colour: t.tab2,
              opacity: 1,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'rank position (1 = top)', limits: RANK_RANGE, format: whole },
          y: { label: 'push −∂L/∂s', limits: pushRange },
        },
      ),
    [push, pushRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Where each ranking loss pushes the scores"
      caption="Six items for one user or query, with relevance labels shown by colour (blue 0, orange 1, green 2, amber 3). Drag any item's score up or down. The ink arrows show $-\partial L / \partial s$ for the chosen loss, the direction one gradient step moves each score, scaled so the longest arrow is one unit. The lower panel shows the same push by rank position, top first. Pointwise losses push every item towards its own label, wherever it is ranked. Pairwise losses push each misordered pair apart. Listwise losses and LambdaRank concentrate the push near the top of the list, where the ranking metrics are decided."
      controls={
        <>
          <Select label="loss" width="auto" value={loss} options={lossOptions} onChange={(v) => set({ loss: v })} />
          <Select
            label="labels"
            width="auto"
            value={preset}
            options={PRESET_OPTIONS}
            onChange={(v) => set({ preset: v })}
          />
          <Button variant="outline" size="sm" onClick={() => setEdited(null)}>
            Reset scores
          </Button>
        </>
      }
      readouts={[
        { label: 'loss', value: formatNumber(value.loss) },
        { label: 'NDCG of this order', value: formatNumber(ndcg(scores, rel)) },
        { label: 'ranking, top first', value: order.join(' › ') },
        { label: 'share of push on the top two', value: `${Math.round(topShare * 100)}%` },
      ]}
    >
      <div className="space-y-4">
        <ResponsiveChart
          aspect={720 / 300}
          narrowAspect={1.3}
          build={buildScores}
          overlay={
            <DraggablePoints
              points={handlePoints}
              labels={ITEMS.map((i) => `item ${i + 1}`)}
              // Each handle in its item's relevance colour: the handle sits on the marker and hides it.
              colour={(i) => slots[rel[i] ?? 0] ?? t.fg}
              constrainEach={(i) => ON_COLUMN[i]}
              onChange={(pts) => {
                const i = pts.findIndex((p, j) => p !== handlePoints[j])
                if (i < 0) return
                setEdited({ preset, scores: scores.map((v, j) => (j === i ? clamp(pts[i][1]) : v)) })
              }}
            />
          }
        />
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildPush} />
      </div>
    </FigureFrame>
  )
}

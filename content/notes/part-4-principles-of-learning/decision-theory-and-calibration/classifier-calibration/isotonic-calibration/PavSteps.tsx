import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, Player, ResponsiveChart, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { pavaAlgorithm, pavaMeans } from 'omai-engine/learn'
import { runAlgorithm } from 'omai-engine/trace'

const SCORES = [0.05, 0.12, 0.2, 0.27, 0.33, 0.41, 0.48, 0.55, 0.62, 0.7, 0.81, 0.9]
const LABELS = [0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1]

type Block = { start: number; end: number; mean: number }
type Prefix = { blocks: Block[]; merges: number; error: number }

/** Blocks after pool adjacent violators has absorbed the first `k` points, left to right, and the pools done so far. */
function pavPrefix(k: number): Omit<Prefix, 'merges'> & { pools: number } {
  const state = runAlgorithm(pavaAlgorithm(LABELS.slice(0, k)), { maxSteps: 4 * k + 4 }).state
  const means = pavaMeans(state)
  const blocks = state.starts.map((start, j) => ({
    start,
    end: (state.starts[j + 1] ?? k) - 1,
    mean: means[j] ?? Number.NaN,
  }))
  return { blocks, pools: state.merges, error: Math.max(0, state.error) }
}

/** Every step of the walk-through, computed up front: the blocks after k cases and the pools the k-th case caused. */
const STEPS: Prefix[] = (() => {
  const prefixes = Array.from({ length: SCORES.length + 1 }, (_, k) => pavPrefix(k))
  return prefixes.map((p, k) => ({
    blocks: p.blocks,
    error: p.error,
    merges: k === 0 ? 0 : p.pools - (prefixes[k - 1]?.pools ?? 0),
  }))
})()

/** Step function through the blocks: each block spans from midway after the previous point to midway before the next. */
function stepLine(blocks: Block[]) {
  const x: number[] = []
  const y: number[] = []
  const edge = (i: number, side: -1 | 1) => {
    const j = i + side
    if (j < 0) return 0
    if (j >= SCORES.length) return 1
    return (SCORES[i] + SCORES[j]) / 2
  }
  for (const b of blocks) {
    x.push(edge(b.start, -1), edge(b.end, 1))
    y.push(b.mean, b.mean)
  }
  return { x, y }
}

/**
 * Pool adjacent violators on twelve labelled scores, one point per step. Each new point starts a block; while a block's
 * mean is below the mean of the block to its left, the two are pooled into one block with their weighted mean.
 */
export function PavSteps() {
  const playback = usePlayback(SCORES.length + 1, { fps: 60 })
  const k = playback.frame
  const { blocks, merges, error } = STEPS[k] ?? STEPS[0]
  const line = useMemo(() => stepLine(blocks), [blocks])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'absorbed cases', x: SCORES.slice(0, k), y: LABELS.slice(0, k), colour: t.tab0 },
            { name: 'remaining cases', x: SCORES.slice(k), y: LABELS.slice(k), colour: t.muted, opacity: 0.7 },
          ]),
          lines([{ name: 'isotonic fit so far', x: line.x, y: line.y, colour: t.fg, width: 2 }]),
        ],
        {
          figure: fig,
          x: { label: 'classifier score', limits: [0, 1] },
          y: { label: 'label / calibrated probability', limits: [-0.05, 1.05] },
        },
      ),
    [k, line, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Pool adjacent violators, one point at a time"
      caption="Twelve calibration cases sorted by score, with labels 0 or 1. Step through them from the left. Each new case starts its own block at its label. Whenever a block's value is lower than the block to its left, the monotonicity constraint is violated and the two blocks are pooled at their average. The final step function is the isotonic calibration map."
      playback={playback}
      controls={
        <div className="w-full">
          <Player controller={playback} stamp={(f) => `cases absorbed: ${f}`} />
        </div>
      }
      readouts={[
        { label: 'cases absorbed', value: `${k} of ${SCORES.length}` },
        { label: 'blocks', value: blocks.length },
        { label: 'pools in the last step', value: merges },
        { label: 'squared error', value: formatNumber(error) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}

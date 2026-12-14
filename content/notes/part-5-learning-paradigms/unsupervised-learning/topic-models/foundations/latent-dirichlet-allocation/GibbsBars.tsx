import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { K, TRUE_TOPICS, V, corpus, distanceToTruth, initialise, logLikelihood, sweep, topicWord } from './gibbs'

const WORDS = Array.from({ length: V }, (_, w) => w + 1)
const TOPICS = Array.from({ length: K }, (_, k) => k + 1)
/** Sweeps computed up front for the walk-through. */
const SWEEPS = 60

/** Topic labels are arbitrary; greedily pair each learned topic with its closest unused true topic for display. */
function alignToTruth(phi: number[][]): number[][] {
  const pairs = phi.flatMap((row, k) =>
    TRUE_TOPICS.map((t, j) => ({ k, j, d: row.reduce((s, v, w) => s + Math.abs(v - t[w]), 0) })),
  )
  pairs.sort((a, b) => a.d - b.d)
  const slot = new Array<number>(K).fill(-1)
  const used = new Set<number>()
  for (const { k, j } of pairs) {
    if (slot[j] !== -1 || used.has(k)) continue
    slot[j] = k
    used.add(k)
  }
  return slot.map((k) => phi[k])
}

/** What the figure shows after each sweep: the aligned topic–word table, the log-likelihood, the distance to the truth. */
type Snapshot = { shown: number[][]; ll: number; distance: number }

/** A topic–word table as cells: words across, topics up. */
const table = (z: number[][]) =>
  heatmap(z, { x: WORDS, y: TOPICS, smooth: 'cells', ramp: palette.sequential, range: [0, 0.4], label: '$\\phi$' })
const TRUE_TABLE = table(TRUE_TOPICS)

export function GibbsBars() {
  const docs = useMemo(() => corpus(200, 40, 0), [])
  const { values: state, set } = useParams({ alpha: 0.3, beta: 0.1, seed: 1 })
  const { alpha, beta, seed } = state
  const tk = useTokens()
  const trace = useMemo(() => {
    const snap = (s: ReturnType<typeof initialise>): Snapshot => {
      const phi = topicWord(s, beta)
      return { shown: alignToTruth(phi), ll: logLikelihood(s, beta), distance: distanceToTruth(phi) }
    }
    let s = initialise(docs, seed)
    const out = [snap(s)]
    for (let i = 0; i < SWEEPS; i++) {
      s = sweep(docs, s, alpha, beta)
      out.push(snap(s))
    }
    return out
  }, [docs, seed, alpha, beta])
  // Sweeps made: the walk-through position. It counts sweeps, so it keeps its meaning when the priors change.
  const walk = usePlayback(SWEEPS + 1, { fps: 60 })
  const step = walk.frame
  const now = trace[step]
  const learned = useMemo(() => table(now.shown), [now])
  const llRange = useHeldRange(fitRange(trace.slice(0, step + 1).map((t) => t.ll)))

  const buildTrue = useCallback(
    (fig: Figure) => cartesian([TRUE_TABLE], { figure: fig, x: { label: 'word' }, y: { label: 'true topic' } }),
    [],
  )
  const buildLearned = useCallback(
    (fig: Figure) => cartesian([learned], { figure: fig, x: { label: 'word' }, y: { label: 'learned topic' } }),
    [learned],
  )
  const buildLl = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'log-likelihood',
              x: trace.slice(0, step + 1).map((_, i) => i),
              y: trace.slice(0, step + 1).map((t) => t.ll),
              colour: tk.tab0,
              width: 2,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'sweep', limits: [0, SWEEPS] },
          y: { label: '$\\log p(\\mathbf{w} \\mid \\mathbf{z})$', limits: llRange },
        },
      ),
    [trace, step, llRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Collapsed Gibbs sampling recovers the bars topics"
      playback={walk}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-2">
            <NumberField
              label="$\alpha$ (document–topic prior)"
              value={alpha}
              onChange={(v) => set({ alpha: v })}
              min={0.05}
              max={2}
              step={0.05}
            />
            <NumberField
              label="$\beta$ (topic–word prior)"
              value={beta}
              onChange={(v) => set({ beta: v })}
              min={0.01}
              max={1}
              step={0.01}
            />
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} integer />
          </div>
          <Player controller={walk} stamp={(k) => `sweeps ${k} of ${SWEEPS}`} />
        </div>
      }
      caption="The vocabulary is nine words on a $3 \times 3$ grid. The six true topics (left) are the three rows and three columns of the grid. 200 documents of 40 words were generated from them. Starting from random assignments, each sweep resamples every token's topic. Play through the first sweeps: the learned topic–word distributions (middle, matched to the true topics for display) sharpen into bars within about 20 sweeps, and the log-likelihood $\log p(\mathbf{w} \mid \mathbf{z})$ (right) levels off."
      readouts={[
        { label: 'sweeps', value: String(step) },
        { label: 'log p(w | z)', value: formatNumber(now.ll) },
        { label: 'mean distance to nearest true topic', value: formatNumber(now.distance) },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-3">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={240 / 280} build={buildTrue} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={240 / 280} build={buildLearned} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={240 / 280} build={buildLl} />
      </div>
    </FigureFrame>
  )
}

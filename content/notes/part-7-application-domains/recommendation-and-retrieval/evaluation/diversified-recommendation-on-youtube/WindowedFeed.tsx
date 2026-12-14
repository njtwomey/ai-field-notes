import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { eigh } from 'omai-engine/numerics/linalg'
import { projectPsd } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { greedyMap } from 'omai-engine/stochastic'
import { item, toArray, toFlat } from 'omai-engine/tensor'
import { jaccard } from 'omai-engine/text'

const TOPICS = ['basketball', 'cooking', 'music', 'comedy']
const N = 32
const SHOWN = 20
/** The pointwise scorer favours basketball: the redundancy the paper starts from. */
const TOPIC_QUALITY = [0.85, 0.72, 0.7, 0.66]

type Video = { topic: number; tokens: Set<string>; q: number }

/** Candidate videos: each has its topic's three core tokens, two of its six other tokens, and a quality score. */
function candidates(): Video[] {
  const r = new Generator(keyFromPath(0, 'youtube-dpp-feed'))
  const uniform = () => item(r.uniform([]))
  return Array.from({ length: N }, (_, i) => {
    const topic = i % TOPICS.length
    const tokens = new Set([`${topic}:a`, `${topic}:b`, `${topic}:c`])
    while (tokens.size < 5) tokens.add(`${topic}:${Math.floor(uniform() * 6)}`)
    return { topic, tokens, q: Math.min(1, TOPIC_QUALITY[topic] + 0.1 * (uniform() - 0.5)) }
  })
}
const VIDEOS = candidates()

/** Jaccard distances 1 − |A ∩ B| / |A ∪ B| between the videos' token sets. */
const D = VIDEOS.map((a) => VIDEOS.map((b) => 1 - jaccard(a.tokens, b.tokens)))

/** L_ii = q_i², L_ij = α q_i q_j exp(−D_ij / 2σ²); negative eigenvalues (possible when α > 1) are set to zero. */
function kernel(alpha: number, sigma: number): { L: number[][]; clipped: number } {
  const raw = VIDEOS.map((a, i) =>
    VIDEOS.map((b, j) => (i === j ? a.q * a.q : alpha * a.q * b.q * Math.exp(-D[i][j] / (2 * sigma * sigma)))),
  )
  const clipped = toFlat(eigh(raw).eigenvalues).filter((l) => l < 0).length
  if (!clipped) return { L: raw, clipped }
  // The nearest PSD matrix: the eigendecomposition with negative eigenvalues set to zero.
  return { L: toArray(projectPsd(raw)) as number[][], clipped }
}

/**
 * Greedy size-k maximisation of det(L_Y) over the items in `pool` (incremental Cholesky, Chen et al.), on the kernel
 * restricted to the pool; returns them in order. The choice stops early once no item adds volume (a rank-deficient,
 * clipped kernel), and the next window starts afresh.
 */
function greedy(L: number[][], pool: number[], k: number): number[] {
  const sub = pool.map((i) => pool.map((j) => L[i][j]))
  return greedyMap(sub, k).map((t) => pool[t])
}

/** Algorithm 1 of Wilhelm et al.: fill the feed k videos at a time, each window a greedy DPP choice among the rest. */
function windowedFeed(L: number[][], k: number): number[] {
  let rest = VIDEOS.map((_, i) => i)
  const feed: number[] = []
  while (rest.length) {
    const window = greedy(L, rest, Math.min(k, rest.length))
    feed.push(...window)
    rest = rest.filter((i) => !window.includes(i))
  }
  return feed
}

const BY_QUALITY = VIDEOS.map((_, i) => i).sort((a, b) => VIDEOS[b].q - VIDEOS[a].q)

/** Distinct topics among the first n videos of a feed, and the longest run of one topic. */
function summary(feed: number[], n: number) {
  const top = feed.slice(0, n).map((i) => VIDEOS[i].topic)
  let run = 1
  let best = 1
  for (let t = 1; t < SHOWN; t++) {
    run = VIDEOS[feed[t]].topic === VIDEOS[feed[t - 1]].topic ? run + 1 : 1
    best = Math.max(best, run)
  }
  return { topics: new Set(top).size, run: best }
}

const ROW_LABELS = ['sorted by quality q', 'windowed DPP']

export function WindowedFeed() {
  const t = useTokens()
  const { values, set } = useParams({ alpha: 0.9, sigma: 0.8, k: 6 })
  const { alpha, sigma, k } = values
  const kern = useMemo(() => kernel(alpha, sigma), [alpha, sigma])
  const feed = useMemo(() => windowedFeed(kern.L, k), [kern, k])

  const build = useCallback(
    (fig: Figure) => {
      const slots = [t.tab0, t.tab1, t.tab2, t.tab3]
      const rows = [BY_QUALITY, feed]
      return cartesian(
        [
          points(
            TOPICS.map((name, topic) => {
              const x: number[] = []
              const y: number[] = []
              rows.forEach((row, r) =>
                row.slice(0, SHOWN).forEach((i, pos) => {
                  if (VIDEOS[i].topic !== topic) return
                  x.push(pos + 1)
                  y.push(r)
                }),
              )
              return { name, x, y, colour: slots[topic], size: 13 }
            }).filter((set) => set.x.length > 0),
          ),
        ],
        {
          figure: fig,
          x: { label: 'position in the feed', limits: [0.5, SHOWN + 0.5] },
          y: {
            label: 'ranking',
            limits: [-0.5, 1.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (ROW_LABELS[v] ?? '') : ''),
          },
        },
      )
    },
    [feed, t],
  )

  const sorted = summary(BY_QUALITY, 8)
  const dpp = summary(feed, 8)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A homepage feed, sorted by quality or chosen by a DPP"
      controls={
        <>
          <NumberField
            label="$\alpha$ (off-diagonal scale)"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.05}
            max={3}
            step={0.05}
            ladder={[0.5, 0.9, 1.5]}
          />
          <NumberField
            label="$\sigma$ (similarity width)"
            value={sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.1}
            max={2}
            step={0.05}
            ladder={[0.4, 0.8, 1.2]}
          />
          <NumberField
            label="window size $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={N}
            step={1}
            integer
            ladder={[1, 6, 12]}
          />
        </>
      }
      readouts={[
        { label: 'topics in top 8 (sorted, DPP)', value: `${sorted.topics}, ${dpp.topics}` },
        { label: 'longest same-topic run (sorted, DPP)', value: `${sorted.run}, ${dpp.run}` },
        { label: 'eigenvalues clipped', value: String(kern.clipped) },
        {
          label: 'mean q of top 8 (sorted, DPP)',
          value: `${formatNumber(BY_QUALITY.slice(0, 8).reduce((s, i) => s + VIDEOS[i].q, 0) / 8)}, ${formatNumber(feed.slice(0, 8).reduce((s, i) => s + VIDEOS[i].q, 0) / 8)}`,
        },
      ]}
      caption="Thirty-two candidate videos in four topics; the pointwise scorer rates basketball highest, so sorting by quality opens the feed with a run of basketball. The DPP feed is built as YouTube built it: a greedy most-likely set of $k$ videos for the top window, then the next $k$ from the rest, and so on. Distances are Jaccard distances between the videos' tokens. With $k = 1$ each window is the single best video, which is the sorted feed again. Raising $\alpha$ or $\sigma$ strengthens the repulsion; $\alpha$ above 1 can make the kernel non-PSD, and negative eigenvalues are then set to zero."
    >
      <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={build} />
    </FigureFrame>
  )
}

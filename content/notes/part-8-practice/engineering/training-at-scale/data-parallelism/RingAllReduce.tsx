import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { plotAspect } from '../../../_shared/figure-helpers'

/**
 * Ring all-reduce on N workers, each holding N chunks. Cell (chunk c, worker i) counts how many workers' gradients have
 * been summed into worker i's copy of chunk c. Reduce-scatter adds a neighbour's partial sum; all-gather copies a
 * finished chunk.
 */
function simulate(n: number, steps: number): number[][] {
  let c = Array.from({ length: n }, () => new Array<number>(n).fill(1))
  for (let s = 0; s < steps; s++) {
    const next = c.map((row) => [...row])
    const gather = s >= n - 1
    const k = gather ? s - (n - 1) : s
    for (let i = 0; i < n; i++) {
      const chunk = (((gather ? i + 1 - k : i - k) % n) + n) % n
      const to = (i + 1) % n
      next[to][chunk] = gather ? c[i][chunk] : next[to][chunk] + c[i][chunk]
    }
    c = next
  }
  return c
}

export function RingAllReduce() {
  const { values, set } = useParams({ n: 4 })
  const n = values.n
  const total = 2 * (n - 1)
  // The walk-through restarts at step 0 when N changes.
  const playback = usePlayback(total + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [n, pause, seek])
  const s = Math.min(playback.frame, total)
  const z = useMemo(() => simulate(n, s), [n, s])
  const axis = useMemo(() => Array.from({ length: n }, (_, i) => i + 1), [n])
  const phase = s === 0 ? 'start' : s <= n - 1 ? 'reduce-scatter' : 'all-gather'

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(z, {
            x: axis,
            y: axis,
            smooth: 'cells',
            ramp: palette.sequential,
            range: [1, n],
            label: 'workers summed',
          }),
        ],
        {
          figure: fig,
          x: { label: 'chunk', limits: [0.5, n + 0.5], ticks: { interval: 1 } },
          y: { label: 'worker', limits: [0.5, n + 0.5], ticks: { interval: 1 } },
        },
      ),
    [z, axis, n],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Ring all-reduce, one step at a time"
      purpose="Step through ring all-reduce and see each worker's chunks summed in reduce-scatter and copied in all-gather."
      caption="Each worker's gradient is split into N chunks. In every step, each worker sends one chunk to its right-hand neighbour. During reduce-scatter the neighbour adds the chunk to its own copy; after N − 1 steps each worker holds one chunk summed over all N workers. During all-gather the finished chunks travel round the ring and are copied. Colour counts the workers summed into each copy."
      playback={playback}
      controls={
        <>
          <NumberField label="workers N" value={n} onChange={(v) => set({ n: v })} min={2} max={8} step={1} integer />
          <div className="w-full">
            <Player controller={playback} stamp={(k) => `step ${Math.min(k, total)} of ${total}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'phase', value: phase },
        { label: 'data sent per worker', value: `${s} × S/N = ${formatNumber(s / n)} S` },
        { label: 'total after 2(N − 1) steps', value: `${formatNumber(total / n)} S` },
      ]}
    >
      <ResponsiveChart aspect={plotAspect(280)} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}

import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/figure'
import type { PursuitInput, PursuitOutput } from './pursuit.stage'

/** Frames in the clip (fixed by `surveillanceVideo`'s default). */
const FRAMES = 40

/** Pixel p of frame t from a pixels × frames matrix, as heatmap rows (row 0 at the bottom, so the top row is last). */
function frameImage(m: number[][], t: number, height: number, width: number): number[][] {
  return Array.from({ length: height }, (_, r) =>
    Array.from({ length: width }, (_, c) => m[(height - 1 - r) * width + c]?.[t] ?? Number.NaN),
  )
}

/** ‖A_t − B_t‖ / ‖B_t‖ for each frame t (columns). */
function frameErrors(a: number[][], b: number[][]): number[] {
  const frames = b[0]?.length ?? 0
  return Array.from({ length: frames }, (_, t) => {
    let num = 0
    let den = 0
    for (let p = 0; p < b.length; p++) {
      num += (a[p][t] - b[p][t]) ** 2
      den += b[p][t] ** 2
    }
    return Math.sqrt(num / den)
  })
}

export function RobustPcaVideo() {
  const { values: fig, set } = useParams({ scale: 1, corruption: 0.1, seed: 0 })
  const t = useTokens()

  const stages = useMemo(
    () => [
      contentStage<undefined, PursuitOutput>({
        name: 'decomposing',
        module: 'robust-principal-component-analysis/pursuit',
        fn: 'pursueVideo',
        input: (): PursuitInput => ({ seed: fig.seed, corruption: fig.corruption, scale: fig.scale }),
      }),
    ],
    [fig.seed, fig.corruption, fig.scale],
  )
  const job = useJob<PursuitOutput>({ stages, inputs: [fig.seed, fig.corruption, fig.scale] })
  const run = useLastResult(job.result)

  const walk = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [fig.seed, fig.corruption, pause, seek])
  const frame = Math.min(walk.frame, FRAMES - 1)

  const summary = useMemo(() => {
    if (!run) return null
    const top = run.singularValues[0] ?? 1
    const rank = run.singularValues.filter((s) => s > 1e-3 * top).length
    const cells = run.sparse.length * (run.sparse[0]?.length ?? 0)
    const nonzero = run.sparse.flat().filter((v) => Math.abs(v) > 0.01).length / cells
    const pcpErrors = frameErrors(run.low, run.background)
    const pcaErrors = frameErrors(run.pca, run.background)
    const overall = (a: number[][]) => {
      let num = 0
      let den = 0
      a.forEach((row, p) =>
        row.forEach((v, j) => {
          num += (v - run.background[p][j]) ** 2
          den += run.background[p][j] ** 2
        }),
      )
      return Math.sqrt(num / den)
    }
    return { rank, nonzero, pcpErrors, pcaErrors, pcpError: overall(run.low), pcaError: overall(run.pca) }
  }, [run])

  const panel = useCallback(
    (which: 'observed' | 'low' | 'sparse' | 'pca', title: string) => (f: Figure) => {
      const h = run?.height ?? 12
      const w = run?.width ?? 24
      const signed = which === 'sparse'
      const z = run ? frameImage(run[which], frame, h, w) : [[Number.NaN]]
      return cartesian(
        [
          heatmap(z, {
            x: [0, w - 1],
            y: [0, h - 1],
            smooth: 'cells',
            colourBar: false,
            ...(signed
              ? {
                  ramp: [
                    ...palette.diverging.negative,
                    palette.diverging.midpoint[t.mode],
                    ...palette.diverging.positive,
                  ],
                  range: [-1, 1] as [number, number],
                  centre: 0,
                }
              : { ramp: palette.sequential, range: [0, 1] as [number, number] }),
          }),
        ],
        {
          figure: f,
          title,
          aspect: 'equal',
          legend: false,
          tooltip: false,
          x: { show: false, splitLine: false, limits: [-0.5, w - 0.5] },
          y: { show: false, splitLine: false, limits: [-0.5, h - 0.5] },
        },
      )
    },
    [run, frame, t],
  )
  const buildObserved = useMemo(() => panel('observed', 'observed frame $M$'), [panel])
  const buildLow = useMemo(() => panel('low', 'low-rank part $L$ (pursuit)'), [panel])
  const buildSparse = useMemo(() => panel('sparse', 'sparse part $S$ (pursuit)'), [panel])
  const buildPca = useMemo(() => panel('pca', 'rank-2 SVD background'), [panel])

  const frameIndex = useMemo(() => Array.from({ length: FRAMES }, (_, k) => k), [])
  const buildErrors = useCallback(
    (f: Figure) => {
      const pcp = summary?.pcpErrors ?? []
      const pca = summary?.pcaErrors ?? []
      return cartesian(
        [
          lines([
            { name: 'pursuit $L$', x: pcp.length ? frameIndex : [], y: pcp, colour: t.tab0, width: 2 },
            { name: 'rank-2 SVD', x: pca.length ? frameIndex : [], y: pca, colour: t.tab1, width: 2 },
          ]),
          ...(pcp.length
            ? [
                points([
                  {
                    name: 'current frame',
                    x: [frame, frame],
                    y: [pcp[frame], pca[frame]],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 14,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: f,
          title: 'Background error per frame',
          x: { label: 'frame', limits: [0, FRAMES - 1] },
          y: { label: 'relative error $\\lVert \\hat{B} - B \\rVert / \\lVert B \\rVert$', limits: [0, 0.5] },
        },
      )
    },
    [summary, frameIndex, frame, t],
  )

  const busy = job.phase !== 'done'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Principal component pursuit on a surveillance clip"
      playback={walk}
      controls={
        <>
          <NumberField
            label="$\lambda \sqrt{\max(m, n)}$"
            value={fig.scale}
            onChange={(scale) => set({ scale })}
            min={0.2}
            max={4}
            step={0.1}
            ladder={[0.5, 1, 2]}
          />
          <NumberField
            label="share of pixels corrupted"
            value={fig.corruption}
            onChange={(corruption) => set({ corruption })}
            min={0}
            max={0.5}
            step={0.05}
            ladder={[0, 0.1, 0.3]}
          />
          <NumberField
            label="seed"
            value={fig.seed}
            onChange={(seed) => set({ seed })}
            min={0}
            max={50}
            step={1}
            integer
          />
          <Player controller={walk} stamp={(k) => `frame ${k + 1} of ${FRAMES}`} />
        </>
      }
      readouts={[
        { label: 'rank of L', value: summary ? String(summary.rank) : busy ? 'solving…' : '–' },
        {
          label: 'entries of S above 0.01 (truly foreground or corrupted)',
          value: summary && run ? `${formatNumber(summary.nonzero)} (${formatNumber(run.supportShare)})` : '–',
        },
        {
          label: 'background error: pursuit, rank-2 SVD',
          value: summary ? `${formatNumber(summary.pcpError)}, ${formatNumber(summary.pcaError)}` : '–',
        },
        { label: 'ADMM iterations', value: run ? String(run.iterations) : '–' },
      ]}
      caption="Each frame is $12 \times 24$ pixels; the 40 frames are the 40 columns of a $288 \times 40$ matrix $M$. The true background is a fixed scene under a light that brightens over the clip, plus a lamp that flickers: rank 2. A $3 \times 3$ block of intensity 1 crosses from left to right, and a chosen share of all pixels is replaced by uniform noise. Principal component pursuit splits $M$ into $L$ (low rank) and $S$ (sparse; red above zero, blue below) by ADMM in your browser's worker. The rank-2 truncated SVD of $M$, the classical PCA background, smears the block and the noise into every frame. Play to step through the frames: the top row shows the observed frame and the rank-2 SVD background, the second row $L$ and $S$, and the chart below the background error of each frame for pursuit (blue) and the SVD (orange), with the current frame marked by ink diamonds. The default $\lambda = 1/\sqrt{\max(m, n)}$ recovers the background to within 1% with 10% of pixels corrupted. A smaller $\lambda$ makes $S$ cheap, so it takes part of the background; a larger $\lambda$ makes $S$ dear, so the noise leaks into $L$ and its rank jumps."
    >
      <div className="grid grid-cols-2 gap-2">
        <ResponsiveChart aspect={24 / 15} build={buildObserved} />
        <ResponsiveChart aspect={24 / 15} build={buildPca} />
        <ResponsiveChart aspect={24 / 15} build={buildLow} />
        <ResponsiveChart aspect={24 / 15} build={buildSparse} />
      </div>
      <ResponsiveChart aspect={720 / 240} narrowAspect={1.4} build={buildErrors} />
    </FigureFrame>
  )
}

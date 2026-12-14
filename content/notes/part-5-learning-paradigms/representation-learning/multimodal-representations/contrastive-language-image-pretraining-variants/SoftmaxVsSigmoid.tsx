import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import palette from '@design/palette.json'
import { batchSweep, pairGradient, toyBatch, type PairLoss } from '../_shared/pair-losses'

const POOL = 64
const NOISE = 0.25
const LOSSES: { kind: PairLoss; title: string }[] = [
  { kind: 'softmax', title: 'Softmax loss (CLIP): $N \\, \\partial L / \\partial \\ell_{ij}$' },
  { kind: 'sigmoid', title: 'Sigmoid loss (SigLIP): $N \\, \\partial L / \\partial \\ell_{ij}$' },
]

/**
 * One batch of image and text embeddings scored by CLIP's softmax loss and by SigLIP's sigmoid loss: the gradient on
 * every pair's logit (pull on the diagonal, push off it) for each loss, and the push on negatives as the batch grows.
 */
export function SoftmaxVsSigmoid() {
  const t = useTokens()
  const { values, set } = useParams({ n: 16, scale: 10, bias: -5, seed: 1 })
  const { n, scale, bias, seed } = values

  const pool = useMemo(() => toyBatch(keyFromPath(seed, 7), POOL, NOISE), [seed])
  const batch = useMemo(() => pool.similarity.slice(0, n).map((row) => row.slice(0, n)), [pool, n])
  const result = useMemo(
    () => ({
      softmax: pairGradient('softmax', batch, scale, bias),
      sigmoid: pairGradient('sigmoid', batch, scale, bias),
    }),
    [batch, scale, bias],
  )
  const sweep = useMemo(() => batchSweep(pool.similarity, scale, bias), [pool, scale, bias])

  // Pairs whose image and text show the same kind of object: false negatives for both losses.
  const duplicates = useMemo(() => {
    const x: number[] = []
    const y: number[] = []
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++)
        if (i !== j && pool.combination[i] === pool.combination[j]) {
          x.push(j + 1)
          y.push(i + 1)
        }
    return { x, y }
  }, [pool, n])
  const index = useMemo(() => Array.from({ length: n }, (_, i) => i + 1), [n])
  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
    [t.mode],
  )

  const buildMatrix = useCallback(
    (kind: PairLoss, title: string) => (fig: Figure) =>
      cartesian(
        [
          heatmap(result[kind].grad, {
            x: index,
            y: index,
            smooth: 'cells',
            ramp,
            centre: 0,
            range: [-1, 1],
            label: 'pull (−) or push (+)',
            cellText: (v, row, col) => `image ${row + 1}, text ${col + 1}: ${v.toFixed(3)}`,
          }),
          ...(duplicates.x.length
            ? [points([{ name: 'false negative', ...duplicates, colour: t.fg, symbol: 'diamond', size: 7 }])]
            : []),
        ],
        {
          figure: fig,
          title,
          x: { label: 'text $j$', limits: [0.5, n + 0.5] },
          y: { label: 'image $i$', limits: [0.5, n + 0.5] },
          legend: false,
        },
      ),
    [result, index, ramp, duplicates, n, t],
  )
  const buildSoftmax = useMemo(() => buildMatrix('softmax', LOSSES[0].title), [buildMatrix])
  const buildSigmoid = useMemo(() => buildMatrix('sigmoid', LOSSES[1].title), [buildMatrix])

  const k = n - 2
  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'softmax, one negative', x: sweep.sizes, y: sweep.perNegative.softmax, colour: t.tab0, width: 2 },
            {
              name: 'softmax, all of an anchor’s negatives',
              x: sweep.sizes,
              y: sweep.perAnchor.softmax,
              colour: t.tab0,
              width: 2,
              dash: 'dashed',
            },
            { name: 'sigmoid, one negative', x: sweep.sizes, y: sweep.perNegative.sigmoid, colour: t.tab1, width: 2 },
            {
              name: 'sigmoid, all of an anchor’s negatives',
              x: sweep.sizes,
              y: sweep.perAnchor.sigmoid,
              colour: t.tab1,
              width: 2,
              dash: 'dashed',
            },
          ]),
          points([
            {
              x: [n, n, n, n],
              y: [
                sweep.perNegative.softmax[k],
                sweep.perAnchor.softmax[k],
                sweep.perNegative.sigmoid[k],
                sweep.perAnchor.sigmoid[k],
              ],
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'batch size $N$', limits: [2, POOL] },
          y: { label: 'mean push on negatives', scale: 'log', limits: [1e-4, 100] },
        },
      ),
    [sweep, n, k, t],
  )

  const mean = (m: number[][], diagonal: boolean) => {
    let s = 0
    let c = 0
    m.forEach((row, i) =>
      row.forEach((v, j) => {
        if ((i === j) === diagonal) {
          s += v
          c++
        }
      }),
    )
    return c ? s / c : 0
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Softmax against sigmoid loss on one batch"
      caption={`A batch of $N$ image–caption pairs of toy objects (a shape, a size and a colour); each embedding is the object's attribute code plus noise, scaled to unit length, standing in for a trained model's. Top: the gradient of each loss with respect to every pair's logit, times $N$. Blue cells are pulled together (the matching pairs on the diagonal), red cells pushed apart. Diamonds mark false negatives, two pairs that show the same kind of object. The softmax loss shares one unit of push per image row and per text column among the negatives, so each negative's share depends on every other pair in the batch. The sigmoid loss pushes each pair by $\\sigma(t s + b)$, with $s$ the pair's cosine similarity, whatever else is in the batch. Bottom: the push on one negative (solid) and on all of an anchor's negatives (dashed) as the batch grows (each batch is the first $N$ pairs of the same 64). Drag the vertical line to change the batch size. The softmax push per negative falls roughly as $1/N$; the sigmoid push per negative stays level, so an anchor's total push grows with $N$, which the bias $b$ holds down.`}
      controls={
        <>
          <NumberField
            label="batch size $N$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={2}
            max={POOL}
            integer
            ladder={[4, 8, 16, 32, 64]}
          />
          <NumberField
            label="logit scale $t = 1/\tau$"
            value={scale}
            onChange={(v) => set({ scale: v })}
            min={1}
            max={100}
            log
            ladder={[5, 10, 30, 100]}
          />
          <NumberField
            label="sigmoid bias $b$"
            value={bias}
            onChange={(v) => set({ bias: v })}
            min={-20}
            max={5}
            step={0.5}
            ladder={[-10, -5, 0]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'softmax loss', value: formatNumber(result.softmax.loss) },
        { label: 'sigmoid loss', value: formatNumber(result.sigmoid.loss) },
        { label: 'softmax pull on a positive', value: formatNumber(-mean(result.softmax.grad, true)) },
        { label: 'sigmoid pull on a positive', value: formatNumber(-mean(result.sigmoid.grad, true)) },
        { label: 'false negatives in the batch', value: duplicates.x.length },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildSoftmax} />
        <ResponsiveChart className="min-w-0" square build={buildSigmoid} />
      </div>
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={buildSweep}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={n}
            onChange={(v) => set({ n: Math.round(v) })}
            min={2}
            max={POOL}
            step={1}
            label="batch size N"
          />
        }
      />
    </FigureFrame>
  )
}

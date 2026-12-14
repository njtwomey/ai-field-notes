import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { nms as hardNms, softNms } from 'omai-engine/vision'

type Box = { object: string; box: [number, number, number, number]; score: number }
type Method = 'hard' | 'soft'

const METHODS: { value: Method; label: string }[] = [
  { value: 'hard', label: 'greedy (delete)' },
  { value: 'soft', label: 'soft (Gaussian decay)' },
]

// Ten candidate detections of three objects. A and B are two people standing close together; C stands alone.
const BOXES: Box[] = [
  { object: 'A', box: [1, 1, 4, 6], score: 0.95 },
  { object: 'A', box: [1.3, 1.2, 4.2, 6.3], score: 0.8 },
  { object: 'A', box: [0.8, 0.7, 3.7, 5.6], score: 0.7 },
  { object: 'A', box: [1.5, 1.8, 4.4, 6.6], score: 0.4 },
  { object: 'B', box: [2.4, 1.1, 5.4, 6.1], score: 0.9 },
  { object: 'B', box: [2.7, 0.9, 5.7, 5.9], score: 0.75 },
  { object: 'B', box: [2.2, 1.5, 5.2, 6.6], score: 0.5 },
  { object: 'C', box: [7.5, 2, 10, 4.5], score: 0.85 },
  { object: 'C', box: [7.7, 2.2, 10.3, 4.8], score: 0.6 },
  { object: 'C', box: [7.2, 1.8, 9.8, 4.3], score: 0.3 },
]
const XYXY = BOXES.map((b) => b.box)
const SCORES = BOXES.map((b) => b.score)

/**
 * The score of every box after suppression and whether it is kept. Greedy NMS (the engine's `nms`) runs on the boxes
 * scoring at least `scoreThreshold` and sets deleted boxes to 0. Soft-NMS (the engine's `softNms`, Gaussian) decays
 * every score by its overlap with each box kept before it; a box is kept when its decayed score reaches the threshold.
 */
function suppress(method: Method, iouThreshold: number, sigma: number, scoreThreshold: number) {
  if (method === 'soft') {
    const decayed = BOXES.map(() => 0)
    const run = softNms(XYXY, SCORES, { method: 'gaussian', sigma, scoreThreshold: 0.001 })
    run.indices.forEach((i, k) => {
      decayed[i] = run.scores[k]
    })
    return { scores: decayed, kept: decayed.map((s) => s >= scoreThreshold) }
  }
  const candidates = BOXES.map((_, i) => i).filter((i) => SCORES[i] >= scoreThreshold)
  const kept = BOXES.map(() => false)
  if (candidates.length > 0)
    for (const k of hardNms(
      candidates.map((i) => XYXY[i]),
      candidates.map((i) => SCORES[i]),
      iouThreshold,
    ))
      kept[candidates[k]] = true
  return { scores: SCORES.map((s, i) => (kept[i] ? s : 0)), kept }
}

/** Box outlines joined into one series, separated by NaN so that the line breaks between boxes. */
function outlines(boxes: Box[]): { x: number[]; y: number[] } {
  const x: number[] = []
  const y: number[] = []
  for (const { box } of boxes) {
    const [x1, y1, x2, y2] = box
    x.push(x1, x2, x2, x1, x1, NaN)
    y.push(y1, y1, y2, y2, y1, NaN)
  }
  return { x, y }
}

/** Greedy and soft non-maximum suppression on ten candidate boxes around three objects. */
export function NmsExplorer() {
  const tk = useTokens()
  const { values, set } = useParams({ method: 'hard' as Method, iouThreshold: 0.5, sigma: 0.5, scoreThreshold: 0.35 })
  const { method, iouThreshold, sigma, scoreThreshold } = values
  const result = useMemo(
    () => suppress(method, iouThreshold, sigma, scoreThreshold),
    [method, iouThreshold, sigma, scoreThreshold],
  )

  const keptList = BOXES.map((b, i) => ({ b, i }))
    .filter(({ i }) => result.kept[i])
    .sort((p, q) => result.scores[q.i] - result.scores[p.i])
    .map(
      ({ b, i }) => `${b.object} ${b.score.toFixed(2)}${method === 'soft' ? ` → ${result.scores[i].toFixed(2)}` : ''}`,
    )

  const build = useCallback(
    (fig: Figure) => {
      const shown = BOXES.map((b, i) => ({ b, i })).filter(({ i }) => result.kept[i])
      return cartesian(
        [
          lines([
            {
              name: 'suppressed or below score',
              ...outlines(BOXES.filter((_, i) => !result.kept[i])),
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: 'kept', ...outlines(BOXES.filter((_, i) => result.kept[i])), colour: tk.tab0 },
          ]),
          ...(shown.length > 0
            ? [
                points([
                  {
                    name: 'score',
                    x: shown.map(({ b }) => b.box[0]),
                    y: shown.map(({ b }) => b.box[3]),
                    labels: shown.map(({ b, i }) => `${b.object} ${result.scores[i].toFixed(2)}`),
                    labelPosition: 'top',
                    labelColour: tk.tab0,
                    symbol: 'none',
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: '$x$', limits: [0, 11] },
          y: { label: '$y$', limits: [0, 7.5] },
        },
      )
    },
    [result, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Greedy and soft non-maximum suppression"
      caption="Ten candidate boxes around three objects; kept boxes are drawn solid with their score. People A and B stand close together, so their best boxes overlap with IoU 0.35. Greedy NMS keeps the highest-scoring box, deletes every remaining box whose IoU with it exceeds the IoU threshold, and repeats. At a threshold of 0.3 the best box for B is deleted by A's box, and a worse box for B survives instead. At 0.7 duplicates of A and C survive. Soft-NMS deletes nothing: it multiplies each remaining score by $\exp(-\mathrm{IoU}^2/\sigma)$ for every box kept before it, and the score threshold then removes the duplicates. B's best box falls only from 0.90 to 0.70, while the duplicates of A, B and C fall below 0.25."
      controls={
        <>
          <Choice
            label="suppression"
            value={method}
            options={METHODS}
            onChange={(v) => set({ method: v as Method })}
            width="auto"
          />
          {method === 'hard' ? (
            <NumberField
              label="IoU threshold"
              value={iouThreshold}
              onChange={(v) => set({ iouThreshold: v })}
              min={0.1}
              max={0.9}
              step={0.05}
              format={(v) => v.toFixed(2)}
            />
          ) : (
            <NumberField
              label="decay width $\sigma$"
              value={sigma}
              onChange={(v) => set({ sigma: v })}
              min={0.05}
              max={2}
              step={0.05}
              format={(v) => v.toFixed(2)}
            />
          )}
          <NumberField
            label="score threshold"
            value={scoreThreshold}
            onChange={(v) => set({ scoreThreshold: v })}
            min={0}
            max={0.9}
            step={0.05}
            format={(v) => v.toFixed(2)}
          />
        </>
      }
      readouts={[
        { label: 'boxes kept', value: String(keptList.length) },
        {
          label: method === 'soft' ? 'kept (object, score → decayed)' : 'kept (object, score)',
          value: keptList.join(', ') || 'none',
        },
      ]}
    >
      <ResponsiveChart aspect={1.5} label="Candidate boxes, kept and suppressed" build={build} />
    </FigureFrame>
  )
}

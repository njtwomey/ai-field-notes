import { useCallback, useMemo } from 'react'
import { expit } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { apAllPoint, apSampled, interpolated, prCurve } from '../_shared/ap'

const OBJECTS = 12
const BACKGROUND = 6
const COCO_THRESHOLDS = toFlat(linspace(0.5, 0.95, 10))

type Detection = { score: number; object: number; iou: number }

const sigmoid = (z: number) => item(expit(z))

/** Simulated detections: most objects are found with some IoU, some twice, and a few false alarms fire on background. */
function simulate(seed: number): Detection[] {
  const g = new Generator(keyFromPath(0, seed))
  const out: Detection[] = []
  for (let o = 0; o < OBJECTS; o++) {
    if (item(g.uniform([])) < 0.9) {
      const iou = 0.35 + 0.6 * item(g.uniform([])) ** 0.6
      out.push({ object: o, iou, score: sigmoid(6 * (iou - 0.55) + 0.8 * item(g.normal([]))) })
    }
    if (item(g.uniform([])) < 0.25) {
      const iou = 0.3 + 0.4 * item(g.uniform([]))
      out.push({ object: o, iou, score: sigmoid(4 * (iou - 0.7) + 0.8 * item(g.normal([]))) })
    }
  }
  for (let b = 0; b < BACKGROUND; b++) out.push({ object: -1, iou: 0, score: sigmoid(-1 + 1.2 * item(g.normal([]))) })
  return out.sort((a, b) => b.score - a.score)
}

/** Greedy matching in score order: a detection is a true positive if it overlaps an unmatched object by at least t. */
function match(dets: Detection[], t: number): boolean[] {
  const taken = new Set<number>()
  return dets.map((d) => {
    if (d.object < 0 || d.iou < t || taken.has(d.object)) return false
    taken.add(d.object)
    return true
  })
}

/**
 * One class of simulated detections, matched to ground truth at an IoU threshold. The precision–recall curve zigzags;
 * AP integrates its monotone envelope. COCO's mAP averages the 101-point AP over IoU thresholds 0.50 to 0.95.
 */
export function DetectionPr() {
  const tk = useTokens()
  const { values, set } = useParams({ threshold: 0.5, seed: 3 })
  const { threshold, seed } = values

  const r = useMemo(() => {
    const dets = simulate(seed)
    const tp = match(dets, threshold)
    const curve = prCurve(tp, OBJECTS)
    const envelope = curve.recall.map((rv) => interpolated(curve, rv))
    const coco =
      COCO_THRESHOLDS.reduce((s, t) => s + apSampled(prCurve(match(dets, t), OBJECTS), 101), 0) / COCO_THRESHOLDS.length
    return {
      curve,
      envelope,
      tp: tp.filter(Boolean).length,
      fp: tp.length - tp.filter(Boolean).length,
      all: apAllPoint(curve),
      eleven: apSampled(curve, 11),
      hundred: apSampled(curve, 101),
      coco,
    }
  }, [threshold, seed])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'precision at each detection', x: r.curve.recall, y: r.curve.precision, colour: tk.tab0, width: 2 },
            {
              name: 'interpolated envelope',
              x: r.curve.recall,
              y: r.envelope,
              colour: tk.tab1,
              width: 2,
              dash: 'dashed',
            },
          ]),
          points([{ name: 'detections', x: r.curve.recall, y: r.curve.precision, colour: tk.tab0 }]),
        ],
        { figure: fig, x: { label: 'recall', limits: [0, 1] }, y: { label: 'precision', limits: [0, 1.05] } },
      ),
    [r, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Average precision for one class"
      caption={`A detector's outputs for ${OBJECTS} objects, sorted by confidence and matched to ground truth at the IoU threshold: each object can be claimed once, so duplicates and background detections are false positives. Precision zigzags as recall grows; AP is the area under the dashed envelope, the best precision at each recall or higher. Raise the threshold to see strict localisation turn true positives into false ones. COCO's mAP averages the 101-point AP over thresholds 0.50 to 0.95.`}
      controls={
        <>
          <NumberField
            label="IoU threshold"
            value={threshold}
            onChange={(v) => set({ threshold: v })}
            min={0.5}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={40}
            step={1}
            integer
            slider={false}
            format={(v) => String(v)}
          />
        </>
      }
      readouts={[
        { label: 'true / false positives', value: `${r.tp} / ${r.fp}` },
        { label: 'AP (all-point)', value: formatNumber(r.all) },
        { label: 'AP (11-point)', value: formatNumber(r.eleven) },
        { label: 'AP (101-point)', value: formatNumber(r.hundred) },
        { label: 'COCO AP@[.50:.95]', value: formatNumber(r.coco) },
      ]}
    >
      <div className="mx-auto w-full max-w-2xl">
        <ResponsiveChart aspect={672 / 340} narrowAspect={1.2} build={build} />
      </div>
    </FigureFrame>
  )
}

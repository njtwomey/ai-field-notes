import { useMemo } from 'react'
import { FigureFrame, NumberField, useParams } from 'omai-render/react'
import { MathText } from '@/components/content/MathText'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramNode, DiagramSpec } from '@/components/diagram/types'

/** One assumption: the node and group ids it adds (or removes), and a sentence saying what it assumes. */
export type GraphStep = { add: string[]; remove?: string[]; text: string }

const endId = (end: string) => end.split(':')[0]

/**
 * A factor graph built one assumption at a time. Each step reveals its nodes (highlighted while new), the edges whose
 * ends are both visible, and its groups. Edge labels, used for messages, appear from step `labelsFrom` on. Two
 * invisible corner anchors keep the drawing the same size at every step.
 */
export function StepGraph({
  title,
  caption,
  spec,
  steps,
  ariaLabel,
  labelsFrom,
}: {
  title: string
  caption: string
  spec: DiagramSpec
  steps: GraphStep[]
  ariaLabel: string
  labelsFrom?: number
}) {
  const last = steps.length - 1
  const { values, set } = useParams({ step: last })
  const step = Math.min(Math.max(values.step, 0), last)

  const anchors = useMemo((): DiagramNode[] => {
    const xs = spec.nodes.map((n) => n.x ?? 0)
    const ys = spec.nodes.map((n) => n.y ?? 0)
    const corner = (id: string, x: number, y: number): DiagramNode => ({
      id,
      x,
      y,
      shape: 'text',
      label: '',
      w: 0.1,
      h: 0.1,
    })
    return [
      corner('__anchor0', Math.min(...xs) - 1.2, Math.min(...ys) - 1),
      corner('__anchor1', Math.max(...xs) + 1.2, Math.max(...ys) + 1.3),
    ]
  }, [spec])

  const shown = useMemo((): DiagramSpec => {
    const ids = new Set<string>()
    for (const s of steps.slice(0, step + 1)) {
      s.add.forEach((id) => ids.add(id))
      s.remove?.forEach((id) => ids.delete(id))
    }
    const fresh = new Set(step > 0 ? steps[step].add : [])
    const labels = labelsFrom === undefined || step >= labelsFrom
    return {
      ...spec,
      nodes: [
        ...spec.nodes.filter((n) => ids.has(n.id)).map((n) => (fresh.has(n.id) ? { ...n, highlight: true } : n)),
        ...anchors,
      ],
      edges: (spec.edges ?? [])
        .filter((e) => ids.has(endId(e.from)) && ids.has(endId(e.to)))
        .map((e) => (labels ? e : { ...e, label: undefined })),
      groups: (spec.groups ?? [])
        .filter((g) => ids.has(g.id))
        .map((g) => (g.around ? { ...g, around: g.around.filter((n) => ids.has(n)) } : g))
        .filter((g) => !g.around || g.around.length > 0),
    }
  }, [spec, steps, step, labelsFrom, anchors])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title={title}
      caption={caption}
      controls={
        <NumberField
          label="assumption"
          value={step}
          onChange={(v) => set({ step: v })}
          min={0}
          max={last}
          step={1}
          integer
          format={(v) => `${v + 1} of ${steps.length}`}
          draftText={(v) => String(v + 1)}
          parse={(text) => {
            const n = Number(text.trim())
            return text.trim() !== '' && Number.isFinite(n) ? n - 1 : null
          }}
        />
      }
    >
      <Diagram spec={shown} ariaLabel={ariaLabel} />
      <p className="min-h-10 text-sm text-muted-foreground">
        <MathText text={steps[step].text} />
      </p>
    </FigureFrame>
  )
}

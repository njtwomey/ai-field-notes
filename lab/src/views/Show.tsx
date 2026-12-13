/** `Show` and `QuickFigure`: an object's registered view as a panel, or in a standard figure. */
import type { ReactNode } from 'react'
import { FigureFrame, NumberField, Toggle, useParams, type FigureFrameProps, Select } from 'omai-render/react'
import { defaultOptions, kindOf, viewFor } from './registry'

function Missing({ value }: { value: unknown }) {
  return (
    <div className="text-sm text-muted-foreground">
      No view is registered for this object (kind {String(kindOf(value) ?? 'unknown')}).
    </div>
  )
}

/** The registered view of an object, as a panel. `options` override the view's display defaults. */
export function Show({
  value,
  as,
  options,
  step,
}: {
  value: unknown
  as?: string
  options?: Record<string, unknown>
  step?: number
}) {
  const def = viewFor(value, as)
  if (!def) return <Missing value={value} />
  const merged = { ...defaultOptions(def), ...options }
  return <>{def.render(value, merged as Parameters<typeof def.render>[1], { step })}</>
}

/** One display option as a control: a number, a choice among labelled values, or a switch. */
type Knob =
  | { key: string; kind: 'number'; label: string; initial: number; min?: number; max?: number; step?: number }
  | { key: string; kind: 'choice'; label: string; initial: string; options: { value: string; label: string }[] }
  | { key: string; kind: 'toggle'; label: string; initial: boolean }

const field = (o: object, k: string): unknown => (k in o ? (o as Record<string, unknown>)[k] : undefined)
const num = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? v : undefined)

/**
 * The display options of a view as controls, read from the plain descriptors of `registry.ts` (`{ kind: 'number',
 * initial, min, max, step, label }`, `{ kind: 'choice', initial, options, label }`, `{ kind: 'toggle', initial, label }`).
 * A descriptor of another shape is skipped (the view keeps its default).
 */
function knobsOf(options: unknown): Knob[] {
  if (typeof options !== 'object' || options === null) return []
  return Object.entries(options).flatMap(([key, d]): Knob[] => {
    if (typeof d !== 'object' || d === null) return []
    const kind = field(d, 'kind')
    const initial = field(d, 'initial')
    const label = typeof field(d, 'label') === 'string' ? String(field(d, 'label')) : key
    if (typeof initial === 'number') {
      const min = num(field(d, 'min')) ?? num(field(d, 'ge')) ?? num(field(d, 'gt'))
      const max = num(field(d, 'max')) ?? num(field(d, 'le')) ?? num(field(d, 'lt'))
      const step = num(field(d, 'step'))
      return [
        {
          key,
          kind: 'number',
          label,
          initial,
          ...(min === undefined ? {} : { min }),
          ...(max === undefined ? {} : { max }),
          ...(step === undefined ? {} : { step }),
        },
      ]
    }
    if (typeof initial === 'boolean') return [{ key, kind: 'toggle', label, initial }]
    const list = field(d, 'options')
    if (kind === 'choice' && typeof initial === 'string' && Array.isArray(list)) {
      const options = list.flatMap((o: unknown) => {
        if (typeof o === 'string') return [{ value: o, label: o }]
        if (typeof o !== 'object' || o === null) return []
        const v = field(o, 'value')
        const l = field(o, 'label')
        return typeof v === 'string' ? [{ value: v, label: typeof l === 'string' ? l : v }] : []
      })
      return [{ key, kind: 'choice', label, initial, options }]
    }
    return []
  })
}

export type QuickFigureProps = Omit<
  FigureFrameProps,
  'children' | 'title' | 'purpose' | 'controls' | 'width' | 'height'
> & {
  value: unknown
  /** A view key, in place of the default view for the object's kind. */
  as?: string
  title?: string
  /** The figure's purpose; until a specimen states one (TODO(5c)), the view's description stands in. */
  purpose?: ReactNode
}

/**
 * A standard figure (omai-render `FigureFrame`, fluid) around the view of an object: its title, its display options
 * as controls held in `useParams`, the panel.
 */
export function QuickFigure({ value, as, title, purpose, ...frame }: QuickFigureProps) {
  const def = viewFor(value, as)
  const knobs = knobsOf(def?.options)
  const { values, set } = useParams<Record<string, number | string | boolean>>(
    Object.fromEntries(knobs.map((k) => [k.key, k.initial])),
  )
  if (!def)
    return (
      <FigureFrame
        {...frame}
        width="fill"
        height="auto"
        title={title ?? 'Object'}
        purpose={purpose ?? 'No view is registered for this object.'}
      >
        <Missing value={value} />
      </FigureFrame>
    )
  const controls =
    knobs.length === 0 ? undefined : (
      <>
        {knobs.map((k) => {
          const v = values[k.key]
          if (k.kind === 'number')
            return (
              <NumberField
                key={k.key}
                label={k.label}
                value={typeof v === 'number' ? v : k.initial}
                onChange={(x) => set({ [k.key]: x })}
                {...(k.min === undefined ? {} : { min: k.min })}
                {...(k.max === undefined ? {} : { max: k.max })}
                {...(k.step === undefined ? {} : { step: k.step })}
              />
            )
          if (k.kind === 'toggle')
            return (
              <Toggle
                key={k.key}
                label={k.label}
                value={typeof v === 'boolean' ? v : k.initial}
                onChange={(x) => set({ [k.key]: x })}
              />
            )
          return (
            <Select
              key={k.key}
              label={k.label}
              value={typeof v === 'string' ? v : k.initial}
              options={k.options}
              onChange={(x) => set({ [k.key]: x })}
            />
          )
        })}
      </>
    )
  const merged = { ...defaultOptions(def), ...values }
  return (
    <FigureFrame
      {...frame}
      width="fill"
      height="auto"
      title={title ?? def.title?.(value) ?? def.key}
      purpose={purpose ?? def.description}
      controls={controls}
    >
      {def.render(value, merged as Parameters<typeof def.render>[1], {})}
    </FigureFrame>
  )
}

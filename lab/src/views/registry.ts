/**
 * The view registry (design S §4.1–4.2). A **view** draws one omai object as a panel: charts, a table or a diagram,
 * with no frame of its own (a view never renders a `FigureFrame`; its own controls and readouts sit in the panel, above
 * and below its charts). Views are registered by the object's `kind`; `Show` picks the view for an object, and
 * `QuickFigure` / `quickFigure` wrap one in a standard `FigureFrame` for the lab's "show me this object" pages, with
 * the view's display options as the figure's controls.
 *
 *   registerView({ key: 'distribution/density', kind: 'distribution', title: (d) => d.name, render: (d) => <DistributionPanel distribution={d} /> })
 *   <Show value={dist} />                              // the panel alone (a dashboard cell, a page)
 *   <QuickFigure value={dist} purpose="…" />            // the panel in a FigureFrame
 *
 * Display options are plain control descriptors (a number field, a choice, a toggle), so a quick figure holds their
 * values in `useParams(defaultOptions(def))` and draws a `NumberField`, `Select` or `Toggle` per option.
 */
import type { ReactNode } from 'react'

/** What a view may read from its figure beyond the object and its options. */
export type ViewContext = {
  /** The figure's current step, when it has a `Player`. */
  step?: number
}

/** One display option of a view: a number field, a choice among labelled strings, or a toggle. */
export type ViewOption =
  | { kind: 'number'; initial: number; min?: number; max?: number; step?: number; label?: string }
  | { kind: 'choice'; initial: string; options: readonly { value: string; label: string }[]; label?: string }
  | { kind: 'toggle'; initial: boolean; label?: string }

/** A view's display options, by name. */
export type ViewOptions = Record<string, ViewOption>

/** The values of a view's options: a number, a string or a boolean per option. */
export type OptionValues<S extends ViewOptions> = { [K in keyof S]: S[K]['initial'] }

/** A number option. */
export const numberOption = (
  initial: number,
  extra: { min?: number; max?: number; step?: number; label?: string } = {},
): Extract<ViewOption, { kind: 'number' }> => ({ kind: 'number', initial, ...extra })

/** A choice among labelled strings. */
export const choiceOption = (
  options: readonly { value: string; label: string }[],
  initial: string,
  label?: string,
): Extract<ViewOption, { kind: 'choice' }> => ({ kind: 'choice', initial, options, ...(label ? { label } : {}) })

/** A toggle. */
export const toggleOption = (initial: boolean, label?: string): Extract<ViewOption, { kind: 'toggle' }> => ({
  kind: 'toggle',
  initial,
  ...(label ? { label } : {}),
})

export type ViewDef<O = unknown, S extends ViewOptions = ViewOptions> = {
  /** Unique, `kind/name`: 'distribution/density', 'trace/series'. */
  key: string
  /** The object kind it draws (see `kindOf`). */
  kind: string
  /** Narrower than kind: univariate only, 2-D inputs only, a model with `predict`. */
  accepts?: (o: O) => boolean
  /** One line: what the view shows. Listed in the catalog and on the UI kit's views page. */
  description: string
  /** The default title of a quick figure. */
  title?: (o: O) => string
  /** Display options, drawn as the quick figure's controls. */
  options?: S
  render: (o: O, options: OptionValues<S>, ctx: ViewContext) => ReactNode
}

const views: ViewDef[] = []
const kinds: { kind: string; test: (o: unknown) => boolean }[] = []

/** Register a view. Registering a key twice replaces the earlier view (a hot reload). */
export function registerView<O, S extends ViewOptions = Record<never, never>>(def: ViewDef<O, S>): ViewDef<O, S> {
  const at = views.findIndex((v) => v.key === def.key)
  if (at >= 0) views[at] = def as unknown as ViewDef
  else views.push(def as unknown as ViewDef)
  return def
}

/**
 * Teach `kindOf` an object kind that its objects do not name themselves (a distribution, a tensor, a recorded run): the
 * first test that passes wins, before the object's own `kind` field.
 */
export function registerKind(kind: string, test: (o: unknown) => boolean): void {
  if (!kinds.some((k) => k.kind === kind)) kinds.push({ kind, test })
}

/** The kind of an object: the first registered test that matches, else its own `kind` field. */
export function kindOf(o: unknown): string | undefined {
  for (const k of kinds) if (k.test(o)) return k.kind
  if (typeof o === 'object' && o !== null && typeof (o as { kind?: unknown }).kind === 'string')
    return (o as { kind: string }).kind
  return undefined
}

/** Every registered view, in registration order. */
export const registeredViews = (): readonly ViewDef[] => views

/** The view for an object: the named one (`as`), else the first registered whose kind and `accepts` match. */
export function viewFor(o: unknown, as?: string): ViewDef | undefined {
  if (as) return views.find((v) => v.key === as)
  const kind = kindOf(o)
  return views.find((v) => v.kind === kind && (!v.accepts || v.accepts(o)))
}

/** A view's display options at their initial values. */
export const defaultOptions = (def: ViewDef): Record<string, number | string | boolean> =>
  Object.fromEntries(Object.entries(def.options ?? {}).map(([k, d]) => [k, d.initial]))

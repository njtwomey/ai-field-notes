import type { Tokens } from 'omai-render/theme'
import { useTokens } from 'omai-render/react'

/** The colour of class c: the theme's categorical slot `tab<c mod 10>`, as the class views set it on every series. */
export const classColour = (t: Tokens, c: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7, t.tab8, t.tab9][((c % 10) + 10) % 10] ?? t.fg

/**
 * Class chips for the multi-panel data views, whose panels draw no legend of their own: each chip shows the class's
 * colour and count, and a click hides or shows the class in every panel at once. Colours are the categorical slots in
 * class order (`classColour`), which the views set explicitly on each class's series so a hidden class leaves the
 * others' colours alone.
 */
export function ClassLegend({
  names,
  counts,
  hidden,
  onToggle,
}: {
  names: readonly string[]
  counts?: readonly number[]
  hidden: ReadonlySet<number>
  onToggle: (c: number) => void
}) {
  const t = useTokens()
  return (
    <div className="col-span-full flex flex-wrap items-center gap-1.5" role="group" aria-label="classes">
      {names.map((name, c) => {
        const off = hidden.has(c)
        const colour = classColour(t, c)
        return (
          <button
            key={c}
            type="button"
            aria-pressed={!off}
            onClick={() => onToggle(c)}
            title={off ? `Show ${name}` : `Hide ${name}`}
            className={`inline-flex h-6 items-center gap-1.5 rounded-md border px-2 text-xs transition-opacity hover:bg-muted ${off ? 'opacity-45' : ''}`}
          >
            <span
              className="size-2.5 rounded-full"
              style={{ background: off ? 'transparent' : colour, border: `1.5px solid ${colour}` }}
            />
            <span className={off ? 'line-through' : undefined}>{name}</span>
            {counts && <span className="text-muted-foreground tabular-nums">{counts[c]}</span>}
          </button>
        )
      })}
    </div>
  )
}

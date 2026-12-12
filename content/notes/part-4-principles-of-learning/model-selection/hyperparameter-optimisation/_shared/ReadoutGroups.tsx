import { Readouts, type ReadoutItem } from 'omai-render/react'

/** Titled groups of readouts drawn under a figure's charts (aifn's grouped readouts; FigureFrame takes a flat list). */
export function ReadoutGroups({ groups }: { groups: readonly { title: string; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex flex-wrap gap-x-8 gap-y-3">
      {groups.map((g) => (
        <div key={g.title} className="min-w-0">
          <div className="mb-1 text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

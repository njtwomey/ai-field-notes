import { Readouts, type ReadoutItem } from 'omai-render/react'

/** Readouts in titled groups, drawn under a figure's charts (FigureFrame's own readouts are one flat list). */
export function ReadoutGroups({ groups }: { groups: readonly { title: string; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex flex-col gap-2">
      {groups.map((g) => (
        <div key={g.title}>
          <div className="mb-1 text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

"use client";

import { isArray, isRecord } from "@/lib/types";

/**
 * The rest of the payload, as a tree the person can open.
 *
 * Needed because `result` is per-agent: this UI recognises claims, dropped claims, references and
 * chart specs, and everything else would otherwise be invisible. A field the UI quietly swallowed
 * looks exactly like a field the pipeline never produced, so the whole object stays reachable.
 * `<details>` is keyboard-navigable and announces its open state without any JavaScript of ours.
 */

const MAX_DEPTH = 12;

function Scalar({ value }: { value: unknown }) {
  if (value === null) return <span className="text-[color:var(--muted)]">null</span>;
  if (typeof value === "string") return <span className="break-words">{value}</span>;
  if (typeof value === "number" || typeof value === "boolean") {
    return <span className="tabular-nums">{String(value)}</span>;
  }
  return <span className="text-[color:var(--muted)]">(not shown)</span>;
}

function Node({ name, value, depth }: { name: string; value: unknown; depth: number }) {
  if (depth > MAX_DEPTH) {
    return (
      <li>
        <span className="font-medium">{name}</span>:{" "}
        <span className="text-[color:var(--muted)]">(nested too deeply to show)</span>
      </li>
    );
  }

  if (isArray(value)) {
    if (value.length === 0) {
      return (
        <li>
          <span className="font-medium">{name}</span>:{" "}
          <span className="text-[color:var(--muted)]">empty list</span>
        </li>
      );
    }
    return (
      <li>
        <details>
          <summary className="cursor-pointer">
            <span className="font-medium">{name}</span>{" "}
            <span className="text-[color:var(--muted)]">({value.length} item(s))</span>
          </summary>
          <ul className="m-0 list-none border-l border-slate-300 pl-3">
            {value.map((item, index) => (
              <Node key={index} name={`${index}`} value={item} depth={depth + 1} />
            ))}
          </ul>
        </details>
      </li>
    );
  }

  if (isRecord(value)) {
    const entries = Object.entries(value);
    if (entries.length === 0) {
      return (
        <li>
          <span className="font-medium">{name}</span>:{" "}
          <span className="text-[color:var(--muted)]">empty object</span>
        </li>
      );
    }
    return (
      <li>
        <details>
          <summary className="cursor-pointer">
            <span className="font-medium">{name}</span>{" "}
            <span className="text-[color:var(--muted)]">({entries.length} field(s))</span>
          </summary>
          <ul className="m-0 list-none border-l border-slate-300 pl-3">
            {entries.map(([key, child]) => (
              <Node key={key} name={key} value={child} depth={depth + 1} />
            ))}
          </ul>
        </details>
      </li>
    );
  }

  return (
    <li>
      <span className="font-medium">{name}</span>: <Scalar value={value} />
    </li>
  );
}

export function JsonTree({ value, label }: { value: unknown; label: string }) {
  return (
    <details className="rounded border border-[color:var(--line)] bg-white p-3">
      <summary className="cursor-pointer text-sm font-semibold">{label}</summary>
      <ul className="m-0 mt-2 list-none p-0 font-mono text-xs leading-relaxed">
        {isRecord(value) ? (
          Object.entries(value).map(([key, child]) => (
            <Node key={key} name={key} value={child} depth={0} />
          ))
        ) : (
          <Node name="value" value={value} depth={0} />
        )}
      </ul>
    </details>
  );
}

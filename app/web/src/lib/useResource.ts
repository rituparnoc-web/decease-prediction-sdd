import { useCallback, useEffect, useState } from "react";

export type Resource<T> =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "success"; data: T }
  | { status: "error"; error: unknown };

type Keyed<T> = { key: string; resource: Resource<T> };

/**
 * Load a value whenever `key` changes. A result that belongs to an earlier key is never
 * returned, so switching tasks cannot briefly show the previous task's data.
 */
export function useResource<T>(key: string | null, load: () => Promise<T>): [Resource<T>, () => void] {
  const [state, setState] = useState<Keyed<T> | null>(null);
  const [nonce, setNonce] = useState(0);

  useEffect(() => {
    if (key === null) return;
    let active = true;
    setState({ key, resource: { status: "loading" } });
    load().then(
      (data) => {
        if (active) setState({ key, resource: { status: "success", data } });
      },
      (error: unknown) => {
        if (active) setState({ key, resource: { status: "error", error } });
      },
    );
    return () => {
      active = false;
    };
    // `load` is intentionally excluded: callers pass a fresh closure each render and `key` identifies the request.
  }, [key, nonce]);

  const reload = useCallback(() => setNonce((value) => value + 1), []);

  if (key === null) return [{ status: "idle" }, reload];
  if (state === null || state.key !== key) return [{ status: "loading" }, reload];
  return [state.resource, reload];
}

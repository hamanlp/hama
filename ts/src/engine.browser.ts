// Browser asset loader for the WASM engine. Fetches `hama.wasm` and `.hama`
// weight packages relative to the built module (override via explicit URLs).

const assetUrl = (asset: string): string => new URL(`./assets/${asset}`, import.meta.url).toString();

export async function loadWasm(customUrl?: string): Promise<Uint8Array> {
  const url = customUrl ?? assetUrl("hama.wasm");
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch hama.wasm (${res.status} ${res.statusText}): ${url}`);
  }
  return new Uint8Array(await res.arrayBuffer());
}

export async function resolveModelBytes(url: string | undefined, asset: string): Promise<Uint8Array> {
  const target = url || assetUrl(asset);
  const res = await fetch(target);
  if (!res.ok) {
    throw new Error(`Failed to fetch model asset (${res.status} ${res.statusText}): ${target}`);
  }
  return new Uint8Array(await res.arrayBuffer());
}

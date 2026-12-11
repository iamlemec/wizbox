export interface BundledModel {
  label: string;
  modelUrl: string;
  headUrl: string;
  autoload: boolean;
}

export async function getBundledModel(): Promise<BundledModel | null> {
  const configUrl = new URL(`${import.meta.env.BASE_URL}models/default.json`, document.baseURI);
  const response = await fetch(configUrl, { cache: 'no-cache' });
  if (response.status === 404) return null;
  if (!response.ok) throw new Error(`Could not read the bundled model configuration (HTTP ${response.status}).`);
  // Some static hosts return their HTML fallback for a missing file.
  if (response.headers.get('content-type')?.includes('text/html')) return null;
  const config = await response.json();
  if (typeof config?.label !== 'string' || !config.label ||
      typeof config.model !== 'string' || !config.model ||
      typeof config.head !== 'string' || !config.head ||
      (config.version !== undefined && (typeof config.version !== 'string' || !config.version)) ||
      (config.autoload !== undefined && typeof config.autoload !== 'boolean')) {
    throw new Error('Invalid bundled model configuration. Re-export the model with gguf/convert.py.');
  }
  const modelUrl = new URL(config.model, configUrl), headUrl = new URL(config.head, configUrl);
  if (![modelUrl, headUrl].every(url => ['http:', 'https:'].includes(url.protocol))) {
    throw new Error('Bundled model URLs must use HTTP or HTTPS.');
  }
  if (config.version) modelUrl.searchParams.set('v', config.version);
  return { label: config.label, modelUrl: modelUrl.href, headUrl: headUrl.href, autoload: config.autoload === true };
}

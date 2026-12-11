import { createHash } from 'node:crypto';
import { createReadStream, constants } from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { parseHead } from '../src/detector.ts';

const root = fileURLToPath(new URL('../', import.meta.url));
const { values } = parseArgs({ options: {
  model: { type: 'string' }, head: { type: 'string' },
  autoload: { type: 'boolean', default: false },
} });
const model = path.resolve(values.model ?? path.join(root,
  '../wizard-boxer/models/r0_ft_full_mean_linear/r0_ft_full_mean_linear-browser-f32.gguf'));
if (!model.endsWith('.gguf')) throw new Error('--model must point to a browser .gguf export.');
const headFile = path.resolve(values.head ?? model.replace(/\.gguf$/, '.head.json'));
const headText = await fs.readFile(headFile, 'utf8');
const head = parseHead(headText);
const hash = createHash('sha256');
for await (const chunk of createReadStream(model)) hash.update(chunk);
// Content-addressed URLs avoid reusing cached weights after a new export.
const version = hash.digest('hex');
const directory = path.join(root, 'public/models');
await fs.mkdir(directory, { recursive: true });
const pending = await fs.mkdtemp(path.join(directory, '.prepare-'));
try {
  const modelName = `${version}.gguf`, headName = `${version}.head.json`;
  await fs.copyFile(model, path.join(pending, modelName), constants.COPYFILE_FICLONE);
  await fs.writeFile(path.join(pending, headName), headText);
  const config = {
    label: `${head.provenance.checkpoint} · ${head.provenance.outtype.toUpperCase()}`,
    model: modelName, head: headName, autoload: values.autoload,
  };
  await fs.writeFile(path.join(pending, 'default.json'), JSON.stringify(config, null, 2) + '\n');
  await fs.rename(path.join(pending, modelName), path.join(directory, modelName));
  await fs.rename(path.join(pending, headName), path.join(directory, headName));
  // Publish the configuration only after both files are ready.
  await fs.rename(path.join(pending, 'default.json'), path.join(directory, 'default.json'));
  console.log(`Bundled ${config.label}\nConfiguration: ${path.join(directory, 'default.json')}\nAutomatic loading: ${config.autoload}`);
} finally {
  await fs.rm(pending, { recursive: true, force: true });
}

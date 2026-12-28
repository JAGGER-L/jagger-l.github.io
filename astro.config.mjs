import { defineConfig } from 'astro/config';
import { fileURLToPath } from 'node:url';
import { validateOutput } from './src/lib/validate-output.js';

const site = process.env.SITE_URL || 'https://jagger-l.github.io';
const base = process.env.SITE_BASE || '/';

export default defineConfig({
  site, base,
  integrations: [{
    name: 'validate-output',
    hooks: {
      'astro:build:done': ({dir}) => validateOutput(fileURLToPath(dir), site, base),
    },
  }],
  output: 'static',
  trailingSlash: 'ignore',
  devToolbar: { enabled: false },
});
